"""一种地形的逐环境越障状态；部分 reset 只清理对应行。"""

import math

import torch

from .stairs_up import StairsUpEdge


class StairsUpRetraction:
    """入台时固定两侧腿长，只累计新增缩腿量，整回合最多一级台阶或凸台高度。"""

    def __init__(self, env, traversal_config=None):
        self.edge = StairsUpEdge(env, traversal_config) if traversal_config is not None else None
        # 局部入口 x、缩腿计分上限、首级台面世界 z。
        self.steps = env.commands.new_tensor([
            [geometry.start_x, geometry.step_height, geometry.origin[2] + geometry.step_height] if name == "stairs_up" else
            [geometry.start_x, geometry.boxes[1][1][2] - geometry.origin[2], geometry.boxes[1][1][2]]
            if name == "platform_ridge_up" else [0., 0., 0.]
            for name, geometry in zip(env.terrain.tile_types, env.terrain.geometries)
        ])
        self.started = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.entry_length = env.commands.new_zeros((env.num_envs, 2))
        self.max_retraction = env.commands.new_zeros(env.num_envs)
        self.delta = torch.zeros_like(self.max_retraction)

    def reset(self, mask):
        if self.edge is not None:
            self.edge.reset(mask)
        for value in (self.started, self.entry_length, self.max_retraction, self.delta):
            value[mask] = 0

    def update(self, env, buffers, in_lane, wheels):
        moving = ~env._standing_command_mask()
        active = buffers.assigned & buffers.was_active
        valid = active & in_lane & ~env.terminated_buf & moving
        if self.edge is not None:
            # 双轮过沿当拍仍可计分，下一拍起停止，落台后再下蹲不算缩腿。
            valid &= ~env.reset_buf & ~self.edge.crossed.all(dim=1)
        steps = self.steps[env.terrain_tile_index]
        local_x = env.base_pos[:, 0] - env.terrain_spawn_centers[:, 0]
        above_step = (local_x >= steps[:, 0]) & (env.base_height > 0.0)
        entered = valid & above_step & ~self.started
        self.entry_length.copy_(torch.where(entered[:, None], env.leg_length, self.entry_length))
        self.started.logical_or_(entered)
        if self.edge is None:
            # 上行平台凸台和旧存档沿用平均腿长。
            shortening = self.entry_length.mean(dim=1) - env.leg_length.mean(dim=1)
        else:
            # 同一拍取较小侧，不能用左右腿先后单独收起的峰值拼出双腿缩短。
            shortening = (self.entry_length - env.leg_length).amin(dim=1)
            self.edge.update(env, wheels, steps, active, valid, above_step)
        retraction = torch.minimum(shortening.clamp_min(0.0), steps[:, 1])
        self.delta.copy_(torch.where(valid & self.started, (retraction - self.max_retraction).clamp_min(0.0), 0.0))
        self.max_retraction.add_(self.delta)


class StairsUpWheelAirborne:
    """先有轮子支撑再双轮离地，每回合只发一次事件。"""

    def __init__(self, env):
        self.supported_seen = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.rewarded = torch.zeros_like(self.supported_seen)
        self.event = torch.zeros_like(self.supported_seen)

    def reset(self, mask):
        for value in (self.supported_seen, self.rewarded, self.event):
            value[mask] = False

    def update(self, env, buffers, in_lane, airborne):
        valid = (buffers.assigned & buffers.was_active & in_lane & ~env.reset_buf
                 & ~env.terminated_buf & ~env._standing_command_mask() & (env.base_contact < 0.5))
        self.event.copy_(valid & self.supported_seen & airborne & ~self.rewarded)
        self.rewarded.logical_or_(self.event)
        self.supported_seen.logical_or_(valid & ~airborne)


class StairsDownLanding:
    """首次接触最后一级下方地面后，独立计满落地振荡窗口。"""

    def __init__(self, env, config):
        self.dt = env.dt
        self.configure(config)
        self.started = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.steps_left = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.gate = torch.zeros_like(self.started)

    def configure(self, config):
        duration = float(config["duration_s"])
        angular_weight = float(config["ang_vel_weight"])
        tolerance = float(config["surface_tolerance_m"])
        if (not all(math.isfinite(value) for value in (duration, angular_weight, tolerance))
                or duration <= 0 or angular_weight < 0 or tolerance <= 0):
            raise ValueError("stairs landing_stability requires positive duration/tolerance and nonnegative ang_vel_weight")
        self.window_steps = max(1, math.ceil(duration / self.dt - 1e-9))
        self.angular_weight, self.surface_tolerance = angular_weight, tolerance

    def reset(self, mask):
        self.started[mask] = False
        self.steps_left[mask] = 0
        self.gate[mask] = False

    def update(self, env, buffers, wheels, edge_x):
        wheel_height = env.terrain.height_at(wheels[..., :2].reshape(-1, 2)).reshape(wheels.shape[:2])
        beyond_edge = wheels[..., 0] - env.terrain_spawn_centers[:, :1] > edge_x[:, None]
        on_surface = (wheels[..., 2] - env.wheel_radius - wheel_height).abs() <= self.surface_tolerance
        contact = (beyond_edge & on_surface & (env.wheel_contact > 0.5)).any(dim=1)
        landed = buffers.assigned & buffers.started & (buffers.elapsed_steps > 1) & contact & ~self.started
        self.steps_left.sub_(1).clamp_min_(0)
        self.steps_left.copy_(torch.where(landed, self.window_steps, self.steps_left))
        self.started.logical_or_(landed)
        self.gate.copy_(buffers.assigned & (self.steps_left > 0))


class RidgeDownTraversal:
    """双轮翻脊进度和中间平台、地面各自的首次着地窗口。"""

    LANDING_WINDOW_S = 0.12
    SURFACE_TOLERANCE_M = 0.02
    VERTICAL_SPEED_SCALE = 0.6  # m/s
    ANGULAR_SPEED_SCALE = 3.0  # rad/s
    TILT_SCALE = math.radians(12.0)

    def __init__(self, env):
        profiles = []
        for name, geometry in zip(env.terrain.tile_types, env.terrain.geometries):
            if name == "platform_ridge_down":
                ground, platform, ridge, approach = geometry.boxes
                profiles.append([ridge[0][0], ridge[1][0], platform[1][0],
                                 approach[1][2], ridge[1][2], platform[1][2], ground[1][2]])
            else:
                # 其他地块仍参加批量计算，使用非零的宽度和高差。
                profiles.append([0., 1., 2., 0., 1., 0., 0.])
        self.profiles = env.commands.new_tensor(profiles)
        self.window_steps = max(1, math.ceil(self.LANDING_WINDOW_S / env.dt - 1e-9))
        self.best_crest = env.commands.new_zeros(env.num_envs)
        self.crest_delta = torch.zeros_like(self.best_crest)
        self.landing_steps = torch.zeros((env.num_envs, 2), device=env.device, dtype=torch.long)
        self.landing_score = env.commands.new_zeros((env.num_envs, 2))

    def reset(self, mask):
        for value in (self.best_crest, self.crest_delta, self.landing_steps, self.landing_score):
            value[mask] = 0

    def update(self, env, buffers, wheels, in_lane):
        profile = self.profiles[env.terrain_tile_index]
        entry, exit_x, edge, approach_z, crest_z, platform_z, ground_z = profile.unbind(1)
        x = wheels[..., 0] - env.terrain_spawn_centers[:, :1]
        bottom = wheels[..., 2] - env.wheel_radius
        active = buffers.was_active & in_lane & ~env.reset_buf & ~env.terminated_buf
        valid = active & ~env._standing_command_mask() & (env.base_contact < 0.5)

        # 轮心距入口一个轮半径时开始，翻脊高度按当前难度的实际高差归一化。
        advance = (x - entry[:, None] + env.wheel_radius) / (exit_x - entry + env.wheel_radius)[:, None]
        lift = (bottom - approach_z[:, None]) / (crest_z - approach_z)[:, None]
        crest = (advance.clamp(0., 1.) * lift.clamp(0., 1.)).amin(dim=1)
        near_ridge = (x <= exit_x[:, None] + env.wheel_radius).all(dim=1)
        self.crest_delta.copy_(torch.where(valid & near_ridge, (crest - self.best_crest).clamp_min(0.), 0.))
        self.best_crest.add_(self.crest_delta)

        # 只看向上的法向支撑，避免把轮子撞立面或墙面摩擦算作着地。
        upward = -(env.wheel_normal_force * env.projected_gravity[:, None, :]).sum(dim=-1)
        supported = upward > env.wheel_contact_force_threshold
        on_platform = (x >= exit_x[:, None]) & (x < edge[:, None]) & ((bottom - platform_z[:, None]).abs() <= self.SURFACE_TOLERANCE_M)
        on_ground = (x >= edge[:, None]) & ((bottom - ground_z[:, None]).abs() <= self.SURFACE_TOLERANCE_M)
        contact = torch.stack((on_platform, on_ground), dim=-1) & supported[..., None]
        self._update_landings(env, contact, active, valid)

    def _update_landings(self, env, contact, active, valid):
        # 任一轮首次着地即启动计时。失去支撑或停车仍消耗窗口，反复触地无法重开。
        ticking = (self.landing_steps > 0) | (active[:, None] & contact.any(dim=1))
        self.landing_steps.add_(ticking).clamp_max_(self.window_steps + 1)
        scoring = valid[:, None] & contact.all(dim=1) & (self.landing_steps <= self.window_steps)
        vz = (env.base_lin_vel * env.projected_gravity).sum(dim=1)
        tilt = 2. * (1. + env.projected_gravity[:, 2]).clamp_min(0.)
        wobble = env.base_ang_vel[:, :2].square().sum(dim=1)
        stable = torch.exp(-(vz / self.VERTICAL_SPEED_SCALE).square()
                           - wobble / self.ANGULAR_SPEED_SCALE**2 - tilt / self.TILT_SCALE**2)
        forward = (env.base_lin_vel[:, 0] / env.commands[:, 0].clamp_min(0.1)).clamp(0., 1.)
        self.landing_score.copy_(torch.where(scoring, (stable * forward / self.window_steps)[:, None], 0.))


class TerrainCrossBuffers:
    def __init__(self, env, config, *, landing_config=None, stairs_up_retraction=False, traversal_config=None,
                 stairs_up_airborne=False, ridge_down=False):
        self.landing = StairsDownLanding(env, landing_config) if landing_config is not None else None
        self.ridge_down = RidgeDownTraversal(env) if ridge_down else None
        self.retraction = StairsUpRetraction(env, traversal_config) if stairs_up_retraction else None
        self.wheel_airborne = StairsUpWheelAirborne(env) if stairs_up_airborne else None
        self.hold_steps = max(1, math.ceil(config["success_hold_s"] / env.dt - 1e-9))
        self.min_upright_cos = math.cos(math.radians(config["max_tilt_deg"]))
        bool_names = ("assigned", "attempted", "attempt_event", "started", "active", "was_active", "success", "failure", "started_event")
        float_names = ("start_x", "goal_x", "max_progress", "progress_delta", "success_event", "failure_event")
        for names, dtype in ((bool_names, torch.bool), (float_names, env.commands.dtype),
                             (("elapsed_steps", "stable_steps"), torch.long)):
            for name in names:
                setattr(self, name, torch.zeros(env.num_envs, device=env.device, dtype=dtype))
        self.path_origin_xy = env.commands.new_zeros((env.num_envs, 2))
        self.path_forward_xy = torch.zeros_like(self.path_origin_xy)
        self._episode_buffers = tuple(getattr(self, name) for name in (
            *bool_names, *float_names, "elapsed_steps", "stable_steps", "path_origin_xy", "path_forward_xy",
        ))

    def reset(self, env, mask, assigned, goals):
        if self.landing is not None:
            self.landing.reset(mask)
        if self.ridge_down is not None:
            self.ridge_down.reset(mask)
        if self.retraction is not None:
            self.retraction.reset(mask)
        if self.wheel_airborne is not None:
            self.wheel_airborne.reset(mask)
        for value in self._episode_buffers:
            value[mask] = 0
        self.assigned[mask] = assigned[mask]
        self.goal_x[mask] = goals[mask]
        self.path_origin_xy[mask] = env.base_pos[mask, :2]
        yaw = torch.deg2rad(env.base_euler[mask, 2])
        self.path_forward_xy[mask] = torch.stack((yaw.cos(), yaw.sin()), dim=-1)

    def update(self, env, rear_x, in_lane, can_start, aligning, *, step_passed=None):
        self.started_event.copy_(self.assigned & ~self.started & ~self.failure & can_start & (rear_x < self.goal_x))
        # 对齐第一拍就算尝试，跳过对齐的回合仍从起步算起。进度和奖励只在起步后激活。
        self.attempt_event.copy_(self.assigned & ~self.attempted & (aligning | self.started_event))
        self.attempted.logical_or_(self.attempt_event)
        self.started.logical_or_(self.started_event)
        self.active.logical_or_(self.started_event)
        self.start_x.copy_(torch.where(self.started_event, rear_x, self.start_x))
        self.was_active.copy_(self.active)
        self.elapsed_steps.add_(self.was_active)

        progress = ((rear_x - self.start_x) / (self.goal_x - self.start_x).clamp_min(1e-6)).clamp(0.0, 1.0)
        valid = self.was_active & in_lane & ~env.terminated_buf
        # 只奖励新的最远进度，往返移动不能重复刷分；物理失败当步不发进度奖励。
        self.progress_delta.copy_(torch.where(valid, (progress - self.max_progress).clamp_min(0.0), 0.0))
        self.max_progress.add_(self.progress_delta)
        supported = ((env.wheel_contact > 0.5).all(dim=1) & (env.base_contact < 0.5)
                     & (-env.projected_gravity[:, 2] >= self.min_upright_cos))
        stable = valid & (rear_x >= self.goal_x) & supported
        self.stable_steps.copy_(torch.where(stable, self.stable_steps + 1, 0))
        succeeded = self.was_active & ((self.stable_steps >= self.hold_steps) if step_passed is None else step_passed)
        failed = self.attempted & env.reset_buf & ~self.success & ~self.failure & ~succeeded
        self.success_event.copy_(succeeded)
        self.failure_event.copy_(failed)
        self.success.logical_or_(succeeded)
        self.failure.logical_or_(failed)
        # 结算后保持结果，直到下一次物理 reset；后续行动不重复结算这次越障。
        self.active.logical_and_(~(succeeded | failed))
