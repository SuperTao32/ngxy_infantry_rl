"""跳跃独占的命令、物理事件、峰值资格和奖励结算状态。"""

import math

import torch

from .config import MODE_HEIGHTS, MODE_NAMES
from .phase import phase_encoding
from .reward_state import JumpRewardState


class JumpBuffers:
    def __init__(self, env, config, phase_durations):
        self.config = config
        self.dt = env.dt
        self.takeoff_steps = math.ceil(phase_durations[0] / env.dt - 1e-9)
        self.min_upright_cos = math.cos(math.radians(config["jump_max_tilt_deg"]))
        self.base_bottom_offset_m = float(config["base_bottom_offset_m"])
        margin = float(config["clearance_margin_m"])
        if not (0 <= self.base_bottom_offset_m < math.inf and 0 < margin < math.inf):
            raise ValueError("Jump requires a positive clearance margin and nonnegative bottom offset")
        self.mode_clearances = env.commands.new_tensor([height + margin for height in MODE_HEIGHTS])

        bool_names = (
            "active", "was_active", "just_completed", "has_taken_off", "has_landed",
            "success_seen", "failure_seen", "landing_support", "rebound_seen", "airtime_ended",
        )
        long_names = ("elapsed_steps", "mode", "start_step", "airtime_steps")
        float_names = (
            "height_reference", "forward_velocity", "ground_height", "clearance_target",
            "jump_base_height", "clearance",
            "takeoff_contact_vertical_velocity", "takeoff_contact_height", "takeoff_velocity_sq",
            "base_link_acceleration_sq", "takeoff_gate", "flight_gate",
            "jump_landing_gate", "jump_landing_event", "jump_invalid",
            "task_success_event", "task_failure_event",
        )
        for names, dtype in ((bool_names, torch.bool), (long_names, torch.long), (float_names, env.commands.dtype)):
            for name in names:
                setattr(self, name, torch.zeros(env.num_envs, dtype=dtype, device=env.device))
        self.pending_mode = torch.full_like(self.mode, -1)
        self.scheduled_mode = torch.full_like(self.mode, -1)
        self.locomotion_commands = torch.zeros_like(env.commands)
        self.wheel_airborne = torch.zeros((env.num_envs, 2), dtype=torch.bool, device=env.device)
        self.base_to_wheel_bottom = env.commands.new_zeros((env.num_envs, 2))
        self.base_link_velocity = env.commands.new_zeros((env.num_envs, 3))
        self._episode_buffers = tuple(getattr(self, name) for name in (*bool_names, *long_names, *float_names)) + (
            self.locomotion_commands, self.wheel_airborne, self.base_to_wheel_bottom, self.base_link_velocity,
        )
        self.jump_reward_state = JumpRewardState(
            env.num_envs, dt=env.dt, min_airborne_time_s=config["takeoff_min_airborne_time_s"],
            device=env.device, dtype=env.commands.dtype,
        )

    def reset(self, mask):
        for value in self._episode_buffers:
            value[mask] = 0
        self.pending_mode[mask] = -1
        self.scheduled_mode[mask] = -1
        self.jump_reward_state.reset(mask)

    def start(self, env, mask, modes, forward_velocity):
        """缓存当前直行命令，并锁存起跳地面和 vx。"""
        self.reset(mask)
        self.mode[mask] = modes
        self.active[mask] = True
        self.locomotion_commands[mask] = env.commands[mask]
        self.forward_velocity[mask] = forward_velocity
        self.ground_height[mask] = env.terrain_height[mask]
        self.clearance_target[mask] = self.mode_clearances[modes]
        velocity = env.robot.get_vel()[mask]
        self.base_link_velocity[mask] = velocity
        self.jump_base_height[mask] = env.base_pos[mask, 2] - self.ground_height[mask]
        support = (env.wheel_contact[mask] > 0.5).any(dim=1) & (env.base_contact[mask] < 0.5)
        self.takeoff_contact_vertical_velocity[mask] = torch.where(support, velocity[:, 2], 0.0)
        self.takeoff_contact_height[mask] = torch.where(support, self.jump_base_height[mask], 0.0)

    def update(self, env, duration_steps):
        self.was_active.copy_(self.active)
        for event in (
            self.just_completed, self.jump_landing_event, self.task_success_event, self.task_failure_event,
            self.takeoff_gate, self.flight_gate, self.jump_landing_gate,
        ):
            event.zero_()
        if not self.active.any():
            return
        self.elapsed_steps.add_(self.active)
        self.just_completed.copy_(self.active & (self.elapsed_steps >= duration_steps[self.mode]))
        velocity = env.robot.get_vel()
        self.base_link_acceleration_sq.copy_(((velocity - self.base_link_velocity) / self.dt).square().sum(dim=1))
        self.base_link_velocity.copy_(velocity)
        self.jump_base_height.copy_(env.base_pos[:, 2] - self.ground_height)
        wheel_center_pos = env.robot.get_links_pos(env.wheel_links_idx)
        wheel_bottom = wheel_center_pos[..., 2] - env.wheel_radius
        self.base_to_wheel_bottom.copy_(env.base_pos[:, 2:3] - wheel_bottom)
        ground = env.terrain.height_at(wheel_center_pos[..., :2].reshape(-1, 2)).reshape(wheel_bottom.shape)
        gap = wheel_bottom - ground
        self.wheel_airborne.copy_((env.wheel_contact <= 0.5) & (gap > self.config["takeoff_min_wheel_clearance_m"]))
        wheel_touching = (env.wheel_contact > 0.5) | (gap <= 0.0)
        airborne = self.wheel_airborne.all(dim=1)
        # 同一拍取最低点，避免机身和轮底在不同时刻达标也被判为成功。
        wheel_clearance = wheel_bottom.amin(dim=1) - self.ground_height
        self.clearance.copy_(torch.minimum(wheel_clearance, self.jump_base_height - self.base_bottom_offset_m))
        # 起跳地面始终用于峰值统计。跳台另按台面高度和向上承重判断落地。
        target_support = (
            (env.wheel_contact > 0.5)
            & ((wheel_bottom - self.ground_height[:, None]).abs() <= self.config["landing_height_tolerance_m"])
        )
        step_jump = getattr(env.terrain_cross, "step_jump", None)
        if step_jump is not None:
            target_support = torch.where((step_jump.mode >= 0)[:, None], step_jump.support(env, wheel_center_pos), target_support)
        self.landing_support.copy_(target_support.any(dim=1))
        body_clear = env.base_contact < 0.5
        supporting = self.active & (env.wheel_contact > 0.5).any(dim=1) & body_clear & ~self.has_taken_off
        self.takeoff_contact_vertical_velocity.copy_(torch.where(supporting, velocity[:, 2], self.takeoff_contact_vertical_velocity))
        self.takeoff_contact_height.copy_(torch.where(supporting, self.jump_base_height, self.takeoff_contact_height))
        self.takeoff_gate.copy_(supporting & (self.elapsed_steps < self.takeoff_steps))

        # 早期反馈从双轮真正离地开始，独立于 2 cm 资格门。首次触地后锁存，反弹不补时。
        free = self.active & body_clear & ~wheel_touching.any(dim=1) & (self.takeoff_contact_vertical_velocity > 0.0)
        self.airtime_ended.logical_or_((self.airtime_steps > 0) & ~free)
        self.airtime_steps.copy_(torch.where(free & ~self.airtime_ended, self.airtime_steps + 1, 0))

        takeoff = self.active & airborne & body_clear & ~self.has_taken_off & (self.takeoff_contact_vertical_velocity > 0.0)
        # 支撑末拍的 base 速度受蹬伸影响。用首次双轮离地帧的同拍高度、速度折算回末次支撑高度。
        rise = self.jump_base_height - self.takeoff_contact_height
        speed_sq = velocity[:, 2].clamp_min(0.0).square() + 2.0 * env.gravity_magnitude * rise
        self.takeoff_velocity_sq.copy_(torch.where(takeoff, speed_sq.clamp_min(0.0), self.takeoff_velocity_sq))
        self.has_taken_off.logical_or_(takeoff)
        landing = self.active & self.has_taken_off & ~self.has_landed & (wheel_touching.any(dim=1) | ~body_clear)
        self.jump_landing_event.copy_(landing)
        self.has_landed.logical_or_(landing)
        invalid = self.active & (-env.projected_gravity[:, 2] < self.min_upright_cos)
        self.jump_invalid.copy_(torch.maximum(self.jump_invalid, invalid.to(self.jump_invalid.dtype)))
        valid = self.jump_invalid < 0.5
        self.takeoff_gate.mul_(valid)
        self.flight_gate.copy_(self.active & self.has_taken_off & ~self.has_landed & airborne & body_clear & valid)
        self.jump_landing_gate.copy_(self.active & self.has_landed & target_support.all(dim=1) & body_clear)
        # 二次起跳历史供奖励使用，首次落地后再次双轮离地即锁存，不能当作首次腾空补成绩。
        self.rebound_seen.logical_or_(self.active & self.has_landed & airborne & body_clear)
        self.active.logical_and_(~self.just_completed)

    def clearance_reached(self):
        state = self.jump_reward_state
        # 世界坐标减去起跳地面时，允许微米级的浮点舍入误差。
        return state.takeoff_qualified & (state.peak_clearance >= self.clearance_target - 1e-6)

    def settle_rewards(self, env):
        """env 已完成本拍终止判定；再确认峰值资格、失败追回及一次性结果。"""
        if not self.was_active.any():
            return
        terminated = self.was_active & env.terminated_buf
        self.jump_invalid.copy_(torch.maximum(self.jump_invalid, terminated.to(self.jump_invalid.dtype)))
        valid = self.jump_invalid < 0.5
        self.takeoff_gate.mul_(valid)
        self.flight_gate.mul_(valid)
        # flight_gate 仅在向上离地后、首次触地前且未失稳时开启。
        self.jump_reward_state.update(self.flight_gate > 0.5, self.clearance, self.jump_base_height, self.was_active & ~valid)
        # 平地看净空，跳台必须在本次起跳后落稳，和 TerrainCross 共用结果。
        succeeded = self.was_active & self.clearance_reached() & valid
        step_jump = getattr(env.terrain_cross, "step_jump", None)
        if step_jump is not None:
            succeeded = torch.where(step_jump.mode >= 0, step_jump.passed, succeeded)
        revoked = self.was_active & self.success_seen & ~valid
        self.task_success_event.copy_(torch.where(revoked, -1.0, (succeeded & ~self.success_seen).float()))
        self.success_seen.logical_or_(succeeded)
        self.success_seen.logical_and_(~revoked)
        failed = self.was_active & (~valid | env.reset_buf | self.just_completed) & ~succeeded
        self.task_failure_event.copy_(failed & ~self.failure_seen)
        self.failure_seen.logical_or_(failed)

    def observations(self, input_steps):
        """模式和相位由当前状态直接生成，不保存重复的观测 buffer。"""
        visible = self.active & (self.elapsed_steps < input_steps[self.mode])
        mode_one_hot = torch.nn.functional.one_hot(self.mode, len(MODE_NAMES)).to(self.height_reference.dtype)
        mode_one_hot.masked_fill_(~visible[:, None], 0.0)
        # 每行按自己的模式归一化，避免逐模式将 GPU 标量转回 CPU。
        progress = self.elapsed_steps * self.dt / (input_steps[self.mode] * self.dt)
        phase_features = torch.where(visible[:, None], phase_encoding(progress, 1.0), 0.0)
        return mode_one_hot, phase_features
