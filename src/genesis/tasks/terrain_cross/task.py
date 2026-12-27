"""越障组件：按地形管理状态、结果统计和附加奖励。"""

from copy import deepcopy
import math

import torch

from .buffers import TerrainCrossBuffers
from .metrics import TerrainCrossMetrics
from .rewards import TerrainCrossRewards
from .reset_sampling import TerrainResetSampler
from .stairs_up import StairsUpApproach
from .step_jump import StepJump
from ...terrains.registry import JUMP_STEPS
from ...reward_buffer import RewardBuffer, migrate_reward_scales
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
        # 旧版保存的配置没有对齐时限和专项奖励，按原规则运行。
        timeout_s = self.config.get("align_timeout_s")
        if timeout_s is not None and not hold_s <= timeout_s < math.inf:
            errors.append("align_timeout_s must be finite and at least align_hold_s")
        if errors:
            raise ValueError("Invalid terrain_cross config:\n- " + "\n- ".join(errors))
        self._tile_goals = env.commands.new_tensor(goals)
        self.buffers = {
            name: TerrainCrossBuffers(
                env, self.config,
                landing_config=self.config["terrains"][name].get("landing_stability") if name == "stairs" else None,
                stairs_up_retraction=name in ("stairs_up", "platform_ridge_up"),
                traversal_config=self.config["terrains"][name].get("traversal") if name == "stairs_up" else None,
                stairs_up_airborne=name in ("stairs_up", "platform_ridge_up"),
                ridge_down=name == "platform_ridge_down",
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
        self.metrics = TerrainCrossMetrics(env.device, self.names)
        self.value = torch.zeros_like(env.reward_buf)
        self.terrain_ids = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
        self._tile_groups = self.terrain_ids.new_tensor([
            self.names.index(name) if name != "plane" else -1 for name in env.terrain.tile_types
        ])
        self.reset_sampler = TerrainResetSampler(env, self.config["terrains"], self.names, self._tile_groups)
        self.commands = torch.zeros_like(env.commands)
        self.parking = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.aligning = torch.zeros_like(self.parking)
        self.align_hold_steps = max(1, math.ceil(hold_s / env.dt - 1e-9))
        self.align_timeout_steps = None if timeout_s is None else max(1, math.ceil(timeout_s / env.dt - 1e-9))
        self.aligned_steps = torch.zeros_like(self.terrain_ids)
        self.align_elapsed_steps = torch.zeros_like(self.terrain_ids)
        self.align_height_misses = torch.zeros_like(self.terrain_ids)
        self.align_yaw_misses = torch.zeros_like(self.terrain_ids)
        self.was_aligning = torch.zeros_like(self.aligning)
        self.align_success_event = torch.zeros_like(self.aligning)
        self.align_timeout_event = torch.zeros_like(self.aligning)
        self.align_rewards = RewardBuffer(
            env.num_envs, env.device, env.dt, lambda name: getattr(self, "_reward_" + name),
            self.config.get("align_reward_scales", {}), event_rewards={"align_success", "align_timeout"},
        )
        self.command_limits = {name: self._command_limits(name) for name in self.names}
        self.stairs_up_approach = None
        if "stairs_up" in self.names and not getattr(env, "manual_control", False):
            approach = self.config["terrains"]["stairs_up"].get("approach")
            if approach is not None:
                self.stairs_up_approach = StairsUpApproach(env, approach)
        self.step_jump = StepJump(env, self.config) if set(self.names).intersection(JUMP_STEPS) else None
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

    def _override_mask(self, *, after_update):
        """门控先于越障判定，奖励在判定后结算。两者都从成功的下一拍恢复 locomotion。"""
        mask = self.assigned & ~self.aligning
        for buffers in self.buffers.values():
            # 成功当拍 success 已置位，但该拍仍属于越障。
            mask &= (~buffers.success | buffers.was_active) if after_update else ~buffers.success
        return mask

    def tracking_gate_parameters(self, defaults):
        """仅越障行进时使用地形门控。"""
        if not self.names:
            return defaults
        parameters = self._tracking_gate_table[self.terrain_ids.clamp_min(0)]
        moving = self._override_mask(after_update=False) & ~self.env._standing_command_mask()
        return {key: torch.where(moving, parameters[:, index], defaults[key])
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
        if self.stairs_up_approach is not None:
            self.stairs_up_approach.apply_commands(commands, self.buffers["stairs_up"], available & ~self.aligning)
        if self.step_jump is not None:
            self.step_jump.approach(env, self, available)

    def reset(self, env, mask):
        self.terrain_ids[mask] = self._tile_groups[env.terrain_tile_index[mask]]
        self.commands[mask] = 0.0
        for value in (self.aligned_steps, self.align_elapsed_steps, self.align_height_misses, self.align_yaw_misses,
                      self.was_aligning, self.align_success_event, self.align_timeout_event):
            value[mask] = 0
        self.align_rewards.reset(mask)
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
        if self.stairs_up_approach is not None:
            self.stairs_up_approach.reset(mask, self.buffers["stairs_up"].assigned)
        if self.step_jump is not None:
            self.step_jump.reset(env, self, mask)

    def _update_alignment(self, env, aligning):
        # 已经发生物理终止或环境截断时，只结算原有失败，不再触发对齐事件。
        self.was_aligning.copy_(aligning & ~env.reset_buf)
        yaw_ok = env.base_euler[:, 2].abs() <= self.align_tolerance_deg
        height_ok = (env.base_height - self.commands[:, 2]).abs() <= self.align_height_tolerance_m
        self.align_elapsed_steps.add_(self.was_aligning)
        self.align_yaw_misses.add_(self.was_aligning & ~yaw_ok)
        self.align_height_misses.add_(self.was_aligning & ~height_ok)
        self.aligned_steps.copy_(torch.where(self.was_aligning & yaw_ok & height_ok, self.aligned_steps + 1, 0))
        self.align_success_event.copy_(self.aligned_steps == self.align_hold_steps)
        if self.align_timeout_steps is not None:
            self.align_timeout_event.copy_(
                self.was_aligning & ~self.align_success_event & (self.align_elapsed_steps >= self.align_timeout_steps)
            )
            # 任务失败不触发物理死亡惩罚，也不按环境时间截断做价值自举。
            env.reset_buf.logical_or_(self.align_timeout_event)

    def _reward_align_success(self):
        return self.align_success_event

    def _reward_align_time(self):
        return self.was_aligning

    def _reward_align_timeout(self):
        return self.align_timeout_event

    def update(self, env, *, contacts=None):
        if not self.names:
            return
        wheels = env.robot.get_links_pos(env.wheel_links_idx)
        rear_x = (wheels[..., 0] - env.terrain_spawn_centers[:, :1]).amin(dim=1)
        half_y = env.terrain.tile_size[1] / 2 - (env.terrain.config["boundary_margin"] or 0.0)
        in_lane = ((wheels[..., 1] - env.terrain_spawn_centers[:, 1:2]).abs() < half_y).all(dim=1)
        in_lane &= ~env.terrain.out_of_bounds(env.base_pos[:, :2], env.terrain_spawn_centers)
        # 对齐首拍就终止也要结算，起身完成当拍仍属于 recovery。
        available = ~env.recovery.buffers.was_active
        aligning = self.aligning & available
        self._update_alignment(env, aligning)
        if self.step_jump is not None:
            self.step_jump.update(env, self, rear_x, in_lane, wheels, contacts)
        can_start = available & ~env.reset_buf & ~self.aligning
        if self.stairs_up_approach is not None:
            can_start = self.stairs_up_approach.update(can_start)
        for index, name in enumerate(self.names):
            buffers = self.buffers[name]
            buffers.update(env, rear_x, in_lane, can_start, aligning,
                           step_passed=self.step_jump.passed if name in JUMP_STEPS else None)
            if buffers.ridge_down is not None:
                buffers.ridge_down.update(env, buffers, wheels, in_lane)
            if buffers.retraction is not None:
                buffers.retraction.update(env, buffers, in_lane, wheels)
            if buffers.wheel_airborne is not None:
                buffers.wheel_airborne.update(env, buffers, in_lane, self.rewards[name].stairs_up_wheels_airborne())
            if buffers.landing is not None:
                edge_x = self._tile_goals[env.terrain_tile_index] - self.config["finish_distance_m"]
                buffers.landing.update(env, buffers, wheels, edge_x)
            finished = self.metrics.record(index, buffers, self.terrain_ids, env.terminated_buf, self.align_timeout_event)
            if not env.evaluation:
                env.terrain.record_results(env.terrain_tile_index, finished, buffers.success)

    def reward_scale_overrides(self, scales):
        """行进按地形覆盖，静止使用统一覆盖；未配置项实时继承 locomotion。"""
        overrides = {}
        standing = self.env._standing_command_mask()
        eligible = self._override_mask(after_update=True)
        moving = eligible & ~standing
        for index, name in enumerate(self.names):
            terrain_scales = self.rewards[name].scales
            for key in terrain_scales.keys() & scales.keys():
                overrides[key] = torch.where(
                    (self.terrain_ids == index) & moving, terrain_scales[key], overrides.get(key, scales[key]),
                )
        standing_scales = self.config["standing_reward_scales"]
        for key in standing_scales.keys() & scales.keys():
            overrides[key] = torch.where(
                eligible & standing, standing_scales[key], overrides.get(key, scales[key]),
            )
        return overrides

    def compute_rewards(self, *, exclude=()):
        self.value.zero_()
        if not self.names:
            return self.value
        # 对齐阶段常为零速度命令，需独立于越障行进的 standing_mask 结算。
        self.value.add_(self.align_rewards.compute(self.was_aligning))
        standing = self.env._standing_command_mask()
        for name, rewards in self.rewards.items():
            buffers = self.buffers[name]
            # 越障失败惩罚只针对已起步的回合。
            self.value.add_(rewards.compute(buffers.was_active, exclude=exclude, standing_mask=standing))
        return self.value

    def episode_metrics(self, mask):
        result = {}
        for index, name in enumerate(self.names):
            prefix = f"terrain_cross/{name}"
            assigned = mask & (self.terrain_ids == index)
            if not assigned.any():
                continue
            result[f"{prefix}/parking"] = self.parking[assigned].float()
            buffers = self.buffers[name]
            attempted = mask & buffers.attempted
            if attempted.any():
                result[f"{prefix}/success"] = buffers.success[attempted].float()
            with_alignment = assigned & (self.align_elapsed_steps > 0)
            if with_alignment.any():
                steps = self.align_elapsed_steps[with_alignment]
                result[f"{prefix}/align_duration_s"] = steps * self.env.dt
                result[f"{prefix}/align_height_miss_rate"] = self.align_height_misses[with_alignment] / steps
                result[f"{prefix}/align_yaw_miss_rate"] = self.align_yaw_misses[with_alignment] / steps
                result.update(self.align_rewards.metrics(with_alignment, prefix))
            selected = mask & buffers.started
            if not selected.any():
                continue
            result.update(self.rewards[name].metrics(selected, prefix))
            result[f"{prefix}/progress"] = buffers.max_progress[selected].clone()
            result[f"{prefix}/duration_s"] = buffers.elapsed_steps[selected].clone() * self.env.dt
            if name == "stairs_up" and self.stairs_up_approach is not None:
                approach = self.stairs_up_approach
                result[f"{prefix}/wait_s"] = approach.wait_steps[selected] * self.env.dt
                result[f"{prefix}/increment_interval_s"] = approach.interval_steps[selected] * self.env.dt
            if name in JUMP_STEPS:
                step = self.step_jump
                launched = selected & (step.actual_distance > 0)
                result[f"{prefix}/launched"] = launched[selected].float()
                if launched.any():
                    result[f"{prefix}/trigger_distance_m"] = step.actual_distance[launched].clone()
                    result[f"{prefix}/trigger_error_m"] = (step.actual_distance - step.distance)[launched]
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
            if name == "stairs_up" and "approach" in options and self.stairs_up_approach is not None:
                self.stairs_up_approach.configure(self.config["terrains"][name]["approach"])
            if name == "stairs_up" and "traversal" in options:
                self.buffers[name].retraction.edge.configure(self.config["terrains"][name]["traversal"])
            if "landing_stability" in options and self.buffers[name].landing is not None:
                self.buffers[name].landing.configure(self.config["terrains"][name]["landing_stability"])
            if "wheel_wall_force" in options:
                self.rewards[name].configure_wheel_wall_force(self.config["terrains"][name]["wheel_wall_force"])
        if "command_ranges" in values or any("commands" in options for options in values.get("terrains", {}).values()):
            self.command_limits = {name: self._command_limits(name) for name in self.names}
            if self.step_jump is not None:
                self.step_jump.validate_commands(self.config)
        if any("tracking_gate" in options for options in values.get("terrains", {}).values()):
            self._configure_tracking_gate()

    def state_dict(self):
        return {
            **{name: rewards.state_dict() for name, rewards in self.rewards.items()},
            "align_rewards": self.align_rewards.state_dict(),
            "standing_reward_scales": deepcopy(self.config["standing_reward_scales"]),
        }

    def load_state_dict(self, state):
        if "align_rewards" in state:
            self.align_rewards.load_state_dict(state["align_rewards"])
        if "standing_reward_scales" in state:
            self.config["standing_reward_scales"] = deepcopy(migrate_reward_scales(state["standing_reward_scales"]))
        for name, rewards in self.rewards.items():
            if name in state:
                rewards.load_state_dict(state[name])
