"""单级跳台的距离触发与落台判定。助跑和跳跃连续执行，保留策略记忆。"""

import math

import torch

from ...terrains.registry import JUMP_STEPS
from ..jump.config import MODE_HEIGHTS


def trigger_distance(speed, knots):
    """按单个模式的速度表线性插值。命令范围在建场或课程切换时校验。"""
    speeds, distances = knots.unbind(1)
    index = torch.searchsorted(speeds.contiguous(), speed.contiguous()).clamp(1, len(speeds) - 1)
    fraction = (speed - speeds[index - 1]) / (speeds[index] - speeds[index - 1])
    return torch.lerp(distances[index - 1], distances[index], fraction.clamp(0, 1))


class StepJump:
    def __init__(self, env, terrain_config):
        cfg = env.jump.config
        landing = cfg["step_landing"]
        self.margin = float(landing["margin_m"])
        self.vertical_limit = float(landing["max_vertical_speed_m_s"])
        if not (0 < landing["max_tilt_deg"] < 90 and 0 <= self.margin < math.inf
                and 0 < self.vertical_limit < math.inf and 0 < landing["stable_time_s"] < math.inf
                and 0 < landing["approach_timeout_s"] < math.inf):
            raise ValueError("Invalid step_landing parameters")
        self.min_cos = math.cos(math.radians(landing["max_tilt_deg"]))
        self.hold_steps = math.ceil(landing["stable_time_s"] / env.dt - 1e-9)
        self.timeout_steps = math.ceil(landing["approach_timeout_s"] / env.dt - 1e-9)
        self.tolerance = cfg["landing_height_tolerance_m"]
        self.clearance_target = float(cfg["clearance_margin_m"])
        self.depth_target = float(terrain_config.get("step_landing_depth_m", 0.30))
        if not (0 < self.clearance_target < math.inf and 0 < self.depth_target < math.inf):
            raise ValueError("clearance_margin_m and step_landing_depth_m must be positive and finite")
        self.tables = {}
        for name, table in zip(JUMP_STEPS, cfg["distance_tables"], strict=True):
            if (len(table) < 2 or any(len(p) != 2 or not 0 <= p[0] < math.inf or not 0 < p[1] < math.inf for p in table)
                    or any(a[0] >= b[0] for a, b in zip(table, table[1:]))):
                raise ValueError(f"{name} requires increasing speeds and positive trigger distances")
            self.tables[name] = env.commands.new_tensor(table)
        self.validate_commands(terrain_config)
        for name, geometry in zip(env.terrain.tile_types, env.terrain.geometries):
            if name in JUMP_STEPS:
                height = MODE_HEIGHTS[JUMP_STEPS.index(name)]
                if geometry.num_steps != 1 or not math.isclose(geometry.step_height, height):
                    raise ValueError(f"{name} requires a single {height:g} m step")

        self.mode = torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long)
        self.edge = env.commands.new_zeros(env.num_envs)
        self.height = torch.zeros_like(self.edge)
        self.distance = torch.zeros_like(self.edge)
        self.actual_distance = torch.zeros_like(self.edge)
        self.requested = torch.zeros_like(self.mode, dtype=torch.bool)
        self.landed_on_top = torch.zeros_like(self.requested)
        self.stable = torch.zeros_like(self.mode)
        self.passed = torch.zeros_like(self.requested)
        self.prev_depth = env.commands.new_zeros((env.num_envs, 2))
        self.prev_clearance = torch.zeros_like(self.prev_depth)
        self.crossed = torch.zeros_like(self.prev_depth, dtype=torch.bool)
        self.pending_clearance = torch.zeros_like(self.edge)
        self.edge_clearance = torch.zeros_like(self.edge)
        self.landing_depth = torch.zeros_like(self.edge)
        self.wall_seen = torch.zeros_like(self.requested)
        self.wall_collision = torch.zeros_like(self.requested)
        self.wall_links = None

    def validate_commands(self, config):
        for name, table in self.tables.items():
            if name not in config["terrains"]:
                continue
            commands = {**config["command_ranges"], **config["terrains"][name]["commands"]}
            low, high = commands["lin_vel_range"]
            if not (0 < low <= high and low >= float(table[0, 0]) - 1e-6 and high <= float(table[-1, 0]) + 1e-6):
                raise ValueError(f"{name} requires positive forward speeds inside its distance table")

    def reset(self, env, cross, mask):
        self.mode[mask] = -1
        for value in (self.edge, self.height, self.distance, self.actual_distance,
                      self.requested, self.landed_on_top, self.stable, self.passed,
                      self.prev_depth, self.prev_clearance, self.crossed, self.pending_clearance,
                      self.edge_clearance, self.landing_depth, self.wall_seen, self.wall_collision):
            value[mask] = 0
        for mode, name in enumerate(JUMP_STEPS):
            if name not in cross.buffers:
                continue
            selected = mask & cross.buffers[name].assigned
            tiles = env.terrain_tile_index[selected]
            self.mode[selected] = mode
            self.edge[selected] = env.terrain_spawn_centers[selected, 0] + cross.reset_sampler.starts[tiles]
            self.height[selected] = MODE_HEIGHTS[mode]
            self.distance[selected] = trigger_distance(cross.commands[selected, 0], self.tables[name])

    def approach(self, env, cross, available):
        remaining = self.edge - env.base_pos[:, 0]
        eligible = available & ~self.requested & ~env.reset_buf & ~cross.aligning & (remaining > 0)
        for mode, name in enumerate(JUMP_STEPS):
            if name not in cross.buffers:
                continue
            due = eligible & cross.buffers[name].active & (remaining <= self.distance)
            if due.any():
                env.jump.trigger(due, mode)

    def support(self, env, wheels):
        # 台面支撑需要轮子越过立面且轮底贴近台面，侧壁摩擦不算。
        upward = -(env.wheel_normal_force * env.projected_gravity[:, None, :]).sum(dim=-1)
        on_top = (wheels[..., 2] - env.wheel_radius - self.height[:, None]).abs() <= self.tolerance
        return ((wheels[..., 0] >= self.edge[:, None] + self.margin) & on_top
                & (upward > env.wheel_contact_force_threshold) & (env.wheel_contact > 0.5))

    def _wall_hit(self, env, contacts):
        """复用本拍轮地接触数据，按世界坐标和接触法向排除台面、侧面与无效槽。"""
        if self.wall_links is None:
            # 局部编号两端各留一个空槽，场景中非机器人 link 查表时映射为 False。
            self.wall_links = torch.zeros(env.robot.n_links + 2, device=env.device, dtype=torch.bool)
            self.wall_links[env.body_contact_links_idx + 1] = True
            self.wall_links[env.base_link_idx + 1] = False
            self.wall_links[torch.as_tensor(env.wheel_links_idx, device=env.device) + 1] = True

        def matches(link):
            return self.wall_links[(link - env.robot.link_start + 1).clamp(0, env.robot.n_links + 1)]

        is_a = matches(contacts["link_a"])
        is_b = matches(contacts["link_b"])
        force = torch.where(is_a[..., None], contacts["force_a"], contacts["force_b"])
        normal = torch.nn.functional.normalize(contacts["normal"], dim=-1)
        position = contacts["position"]
        # 与上台阶立面判据一致，接触点允许 1 cm 穿透或棱边偏差。
        on_wall = (
            contacts["valid_mask"] & (is_a | is_b) & (normal[..., 0].abs() >= 0.5)
            & ((position[..., 0] - self.edge[:, None]).abs() <= 0.01)
            & ((position[..., 1] - env.terrain_spawn_centers[:, 1:2]).abs() <= env.terrain.tile_size[1] / 2)
            & (position[..., 2] >= -0.01) & (position[..., 2] <= self.height[:, None] + 0.01)
            & ((force * normal).sum(dim=-1).abs() > env.wheel_contact_force_threshold)
        )
        return on_wall.any(dim=1)

    def _update_rewards(self, env, wheels, contacts, valid, landed):
        jump = env.jump.buffers
        depth = wheels[..., 0] - self.edge[:, None]
        bottom = env.base_pos[:, 2] - jump.base_bottom_offset_m
        clearance = torch.minimum(wheels[..., 2] - env.wheel_radius, bottom[:, None]) - self.height[:, None]
        # 左右轮可在不同拍过沿。按两拍间的轮心轨迹插值，只认各自第一次正向穿越。
        crossing = (self.prev_depth < 0) & (depth >= 0) & ~self.crossed
        fraction = (-self.prev_depth / (depth - self.prev_depth).clamp_min(1e-8)).clamp(0., 1.)
        gap = torch.lerp(self.prev_clearance, clearance, fraction)
        flying = valid & jump.has_taken_off & (~jump.has_landed | landed)
        score = torch.where(crossing & flying[:, None], (gap / self.clearance_target).clamp(0., 1.), 0.)
        self.crossed.logical_or_(crossing & (self.mode >= 0)[:, None])
        self.prev_depth.copy_(depth)
        self.prev_clearance.copy_(clearance)

        # 过沿可能早于连续腾空资格确认，确认后才发放，落地后不补分。
        qualified = valid & jump.jump_reward_state.takeoff_qualified
        self.pending_clearance.add_(score.mean(dim=1))
        self.edge_clearance.copy_(torch.where(qualified, self.pending_clearance, 0.))
        self.pending_clearance.masked_fill_(qualified | ~flying | landed, 0.)
        self.landing_depth.copy_(torch.where(
            qualified & landed & jump.landing_support,
            (depth.amin(dim=1) / self.depth_target).clamp(0., 1.), 0.,
        ))

        # 失败当拍也扣分。同一次尝试的多点接触和持续挤压只结算一次。
        self.wall_collision.zero_()
        if contacts is not None:
            hit = (self.mode >= 0) & self._wall_hit(env, contacts)
            self.wall_collision.copy_(hit & ~self.wall_seen)
            self.wall_seen.logical_or_(hit)

    def update(self, env, cross, rear_x, in_lane, wheels, contacts):
        jump = env.jump.buffers
        eligible = (self.mode >= 0) & jump.was_active & (jump.mode == self.mode)
        # 只认可首次落地。落在台下再滚上台阶、二次起跳都不能补成绩。
        landed = eligible & (jump.jump_landing_event > 0.5)
        valid = (eligible & in_lane & ~env.reset_buf & ~env.terminated_buf
                 & (jump.jump_invalid < 0.5) & (env.base_contact < 0.5))
        self._update_rewards(env, wheels, contacts, valid, landed)
        self.landed_on_top.copy_(torch.where(landed, jump.landing_support, self.landed_on_top))
        stable = (eligible & self.landed_on_top & jump.jump_reward_state.takeoff_qualified
                  & ~jump.rebound_seen & (jump.jump_invalid < 0.5) & in_lane & ~env.reset_buf
                  & (jump.jump_landing_gate > 0.5) & (jump.base_link_velocity[:, 2].abs() <= self.vertical_limit)
                  & (-env.projected_gravity[:, 2] >= self.min_cos))
        self.stable.copy_(torch.where(stable, self.stable + 1, 0))
        self.passed.copy_(jump.just_completed & (self.stable >= self.hold_steps)
                          & (rear_x >= cross._tile_goals[env.terrain_tile_index]))
        if getattr(env, "manual_control", False):
            return
        # 未触发或落台失败都及时结束本次尝试，避免卡在墙前等整回合超时。
        for name in JUMP_STEPS:
            if name not in cross.buffers:
                continue
            traversal = cross.buffers[name]
            missed = ~self.requested & ((traversal.elapsed_steps >= self.timeout_steps) | (env.base_pos[:, 0] >= self.edge))
            failed = missed | (jump.just_completed & ~self.passed)
            env.reset_buf.logical_or_(traversal.active & failed)
