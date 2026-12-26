"""越障组件：按地形管理状态、结果统计和附加奖励。"""

from copy import deepcopy
import math

import torch

from .buffers import TerrainCrossBuffers
from .rewards import TerrainCrossRewards
from .reset_sampling import TerrainResetSampler
from ..metrics import TaskMetrics
from ...reward_buffer import migrate_reward_scales
from ...utils.tensor_utils import as_range_tensors, sample_uniform
from ...utils.tracking_gate import DEFAULT_TRACKING_GATE_CFG, merge_tracking_gate_config


class TerrainCross:
    def __init__(self, env, config):
        self.env, self.config = env, deepcopy(config)
        self.config["standing_reward_scales"] = migrate_reward_scales(self.config.get("standing_reward_scales", {}))
        self.names = tuple(dict.fromkeys(name for name in env.terrain.tile_types if name != "plane"))
        goals = []
        errors = []
        margin = env.terrain.config["boundary_margin"] or 0.0
        limit = env.terrain.tile_size[0] / 2 - margin
        for name, geometry in zip(env.terrain.tile_types, env.terrain.geometries):
            goal = 0.0 if name == "plane" else geometry.traversal_end + self.config["finish_distance_m"]
            goals.append(goal)
            if name != "plane" and not 0 < goal < limit:
                errors.append(f"{name}: finish x={goal:g} must lie inside (0, {limit:g})")
        if (not math.isfinite(self.config["success_hold_s"]) or self.config["success_hold_s"] < 0
                or not math.isfinite(self.config["finish_distance_m"]) or self.config["finish_distance_m"] < 0
                or not 0 < self.config["max_tilt_deg"] < 90):
            errors.append("success_hold_s/finish_distance_m must be finite and non-negative; max_tilt_deg must be in (0, 90)")
        self.align_tolerance_deg = float(self.config.get("align_tolerance_deg", 5.0))
        if not 0 < self.align_tolerance_deg <= 180:
            errors.append("align_tolerance_deg must be in (0, 180]")
        self.align_height_tolerance_m = float(self.config.get("align_height_tolerance_m", 0.02))
        hold_s = float(self.config.get("align_hold_s", 0.2))
        if not (0 < self.align_height_tolerance_m < math.inf and 0 < hold_s < math.inf):
            errors.append("align_height_tolerance_m and align_hold_s must be positive and finite")
        if errors:
            raise ValueError("Invalid terrain_cross config:\n- " + "\n- ".join(errors))
        self._tile_goals = env.commands.new_tensor(goals)
        self.buffers = {
            name: TerrainCrossBuffers(
                env, self.config,
                landing_config=self.config["terrains"][name].get("landing_stability") if name == "stairs" else None,
                stairs_up_retraction=name in ("stairs_up", "platform_ridge_up"),
                stairs_up_airborne=name in ("stairs_up", "platform_ridge_up"),
            )
            for name in self.names
        }
        self.rewards = {
            name: TerrainCrossRewards(
                env, self.buffers[name], self.config["terrains"][name]["reward_scales"],
                wheel_wall_config=self.config["terrains"][name].get("wheel_wall_force"),
            )
            for name in self.names
        }
        self.metrics = TaskMetrics(env.device, self.names)
        self.value = torch.zeros_like(env.reward_buf)
        self.terrain_ids = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
        self._tile_groups = self.terrain_ids.new_tensor([
            self.names.index(name) if name != "plane" else -1 for name in env.terrain.tile_types
        ])
        self.reset_sampler = TerrainResetSampler(env, self.config["terrains"], self.names, self._tile_groups)
        self.commands = torch.zeros_like(env.commands)
        self.parking = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.aligning = torch.zeros_like(self.parking)
        self.align_hold_steps = math.ceil(hold_s / env.dt - 1e-9)
        self.aligned_steps = torch.zeros_like(self.terrain_ids)
        self.command_limits = {name: self._command_limits(name) for name in self.names}
        self._configure_tracking_gate()

    @property
    def assigned(self):
        return self.terrain_ids >= 0

    def prepare_reset(self, env_ids, tiles):
        """先确定停车回合，出生位置和后续命令使用同一次抽样。"""
        self.parking[env_ids] = False
        if getattr(self.env, "manual_control", False):
            return
        groups = self._tile_groups[tiles]
        for index, name in enumerate(self.names):
            ids = env_ids[groups == index]
            _, _, probability = self.command_limits[name]
            if probability is None:
                probability = self.env.command_cfg["standing_probability"]
            if ids.numel() and probability > 0.0:
                self.parking[ids] = torch.rand(len(ids), device=self.env.device) < probability

    def adjust_reset(self, positions, rpy, lin_vel, ang_vel, tiles, env_ids):
        self.prepare_reset(env_ids, tiles)
        self.reset_sampler.apply(positions, rpy, lin_vel, ang_vel, tiles, self.parking[env_ids])

    def _configure_tracking_gate(self):
        configs = [merge_tracking_gate_config(None, self.config["terrains"][name]["tracking_gate"]) for name in self.names]
        self._tracking_gate_table = self.env.commands.new_tensor([
            [config[key] for key in DEFAULT_TRACKING_GATE_CFG] for config in configs
        ])

    def tracking_gate_parameters(self, defaults):
        """平地和静止命令跟随 locomotion 门控；特殊地形行进时使用独立门控。"""
        if not self.names:
            return defaults
        parameters = self._tracking_gate_table[self.terrain_ids.clamp_min(0)]
        assigned = self.assigned & ~self.aligning & ~self.env._standing_command_mask()
        return {key: torch.where(assigned, parameters[:, index], defaults[key])
                for index, key in enumerate(DEFAULT_TRACKING_GATE_CFG)}

    def _command_limits(self, name):
        config = {**self.config.get("command_ranges", {}), **self.config["terrains"][name]["commands"]}
        probability = config["standing_probability"]
        if probability is not None and not 0.0 <= float(probability) <= 1.0:
            raise ValueError(f"terrain_cross.{name}.commands.standing_probability must be in [0, 1] or None")
        lower, upper = as_range_tensors(
            [config[key] for key in ("lin_vel_range", "ang_vel_range", "base_height_range")],
            3, f"terrain_cross.{name}.commands", device=self.env.device, dtype=self.env.commands.dtype,
        )
        return lower, upper, probability

    def apply_commands(self, commands):
        env = self.env
        if not self.names or getattr(env, "manual_control", False):
            return
        available = self.assigned & ~env.jump.buffers.active & ~env.recovery.buffers.active
        # 奖励结算完再放行，起步后不再因高度或朝向变化重新停车。
        self.aligning &= (self.aligned_steps < self.align_hold_steps) & ~env.jump.buffers.active
        commands[available] = self.commands[available]
        # 调整期直接跟踪越障目标高度，只允许原地转向。
        adjusting = available & self.aligning
        yaw = env.base_euler[:, 2]
        turn_rate = (-3.0 * torch.deg2rad(yaw)).clamp(-1.0, 1.0)
        turn_rate.masked_fill_(yaw.abs() <= self.align_tolerance_deg, 0.0)
        commands[:, 0].masked_fill_(adjusting, 0.0)
        commands[:, 1] = torch.where(adjusting, turn_rate, commands[:, 1])

    def reset(self, env, mask):
        self.terrain_ids[mask] = self._tile_groups[env.terrain_tile_index[mask]]
        self.commands[mask] = 0.0
        self.aligned_steps[mask] = 0
        self.aligning[mask] = False if getattr(env, "manual_control", False) else self.assigned[mask] & ~self.parking[mask]
        goals = self._tile_goals[env.terrain_tile_index]
        for index, name in enumerate(self.names):
            selected = mask & (self.terrain_ids == index)
            count = int(selected.sum())
            if count:
                # 特殊地形命令仅在 reset 采样，普通越障和停车均持有整回合。
                lower, upper, _ = self.command_limits[name]
                self.commands[selected] = sample_uniform(lower, upper, (count,))
                self.commands[selected & self.parking, :2] = 0.0
            # 停车回合不发越障事件、不记录越障失败，也不推进地形难度。
            self.buffers[name].reset(env, mask, (self.terrain_ids == index) & ~self.parking, goals)
            self.rewards[name].reset(mask)

    def update(self, env):
        if not self.names:
            return
        wheels = env.robot.get_links_pos(env.wheel_links_idx)
        rear_x = (wheels[..., 0] - env.terrain_spawn_centers[:, :1]).amin(dim=1)
        half_y = env.terrain.tile_size[1] / 2 - (env.terrain.config["boundary_margin"] or 0.0)
        in_lane = ((wheels[..., 1] - env.terrain_spawn_centers[:, 1:2]).abs() < half_y).all(dim=1)
        in_lane &= ~env.terrain.out_of_bounds(env.base_pos[:, :2], env.terrain_spawn_centers)
        # 每个物理控制步只计一次，起身完成当拍仍属于 recovery。
        ready = ~env.reset_buf & ~env.recovery.buffers.was_active
        aligned = (env.base_euler[:, 2].abs() <= self.align_tolerance_deg) & (
            (env.base_height - self.commands[:, 2]).abs() <= self.align_height_tolerance_m
        )
        self.aligned_steps.copy_(torch.where(ready & self.aligning & aligned, self.aligned_steps + 1, 0))
        can_start = ready & ~self.aligning
        for name, buffers in self.buffers.items():
            buffers.update(env, rear_x, in_lane, can_start)
            if buffers.retraction is not None:
                buffers.retraction.update(env, buffers, in_lane)
            if buffers.wheel_airborne is not None:
                buffers.wheel_airborne.update(env, buffers, in_lane, self.rewards[name].stairs_up_wheels_airborne())
            if buffers.landing is not None:
                edge_x = self._tile_goals[env.terrain_tile_index] - self.config["finish_distance_m"]
                buffers.landing.update(env, buffers, wheels, edge_x)
            self.metrics.start(buffers.started_event, self.terrain_ids)
            finished = (buffers.success_event > 0) | (buffers.failure_event > 0)
            self.metrics.finish(finished, buffers.success, invalid=env.terminated_buf, modes=self.terrain_ids)
            if not env.evaluation:
                env.terrain.record_results(env.terrain_tile_index, finished, buffers.success)

    def reward_scale_overrides(self, scales):
        """行进按地形覆盖，静止使用统一覆盖；未配置项实时继承 locomotion。"""
        overrides = {}
        standing = self.env._standing_command_mask()
        moving = ~standing & ~self.aligning
        for index, name in enumerate(self.names):
            terrain_scales = self.rewards[name].scales
            for key in terrain_scales.keys() & scales.keys():
                overrides[key] = torch.where(
                    (self.terrain_ids == index) & moving, terrain_scales[key], overrides.get(key, scales[key]),
                )
        standing_scales = self.config["standing_reward_scales"]
        for key in standing_scales.keys() & scales.keys():
            overrides[key] = torch.where(
                self.assigned & standing & ~self.aligning, standing_scales[key], overrides.get(key, scales[key]),
            )
        return overrides

    def compute_rewards(self, *, exclude=()):
        self.value.zero_()
        standing = self.env._standing_command_mask()
        for name, rewards in self.rewards.items():
            buffers = self.buffers[name]
            self.value.add_(rewards.compute(
                buffers.was_active | (buffers.failure_event > 0), exclude=exclude, standing_mask=standing,
            ))
        return self.value

    def episode_metrics(self, mask):
        result = {}
        for name, buffers in self.buffers.items():
            prefix = f"terrain_cross/{name}"
            assigned = mask & (self.terrain_ids == self.names.index(name))
            if assigned.any():
                result[f"{prefix}/parking"] = self.parking[assigned].float()
            selected = mask & buffers.started
            if not selected.any():
                continue
            result.update(self.rewards[name].metrics(selected, prefix))
            result[f"{prefix}/progress"] = buffers.max_progress[selected].clone()
            result[f"{prefix}/duration_s"] = buffers.elapsed_steps[selected].clone() * self.env.dt
            result[f"{prefix}/success"] = buffers.success[selected].float()
        return result

    def apply_curriculum(self, values):
        self.config.setdefault("command_ranges", {}).update(deepcopy(values.get("command_ranges", {})))
        standing_scales = migrate_reward_scales(values.get("standing_reward_scales", {}))
        self.config["standing_reward_scales"].update(deepcopy(standing_scales))
        for name, options in values.get("terrains", {}).items():
            for section, overrides in options.items():
                self.config["terrains"][name][section].update(deepcopy(overrides))
            if name not in self.buffers:
                continue
            if "reward_scales" in options:
                self.rewards[name].set_scales(options["reward_scales"])
            if "reset" in options:
                self.reset_sampler.configure(name, self.config["terrains"][name]["reset"])
            if "landing_stability" in options and self.buffers[name].landing is not None:
                self.buffers[name].landing.configure(self.config["terrains"][name]["landing_stability"])
            if "wheel_wall_force" in options:
                self.rewards[name].configure_wheel_wall_force(self.config["terrains"][name]["wheel_wall_force"])
        if "command_ranges" in values or any("commands" in options for options in values.get("terrains", {}).values()):
            self.command_limits = {name: self._command_limits(name) for name in self.names}
        if any("tracking_gate" in options for options in values.get("terrains", {}).values()):
            self._configure_tracking_gate()

    def state_dict(self):
        return {
            **{name: rewards.state_dict() for name, rewards in self.rewards.items()},
            "standing_reward_scales": deepcopy(self.config["standing_reward_scales"]),
        }

    def load_state_dict(self, state):
        if "standing_reward_scales" in state:
            self.config["standing_reward_scales"] = deepcopy(migrate_reward_scales(state["standing_reward_scales"]))
        for name, rewards in self.rewards.items():
            if name in state:
                rewards.load_state_dict(state[name])
