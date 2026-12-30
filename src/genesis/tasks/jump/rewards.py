"""平地跳和跳台共用的跳跃奖励。"""

import math

import torch

from ...reward_buffer import RewardBuffer


class JumpRewards(RewardBuffer):
    def __init__(self, env, buffers, config):
        self.env, self.buffers, self.config = env, buffers, config
        profile = config["height_profile"]
        self.retracted_height = profile["retracted_height_m"]
        self.height_travel = max(profile["extended_height_m"] - self.retracted_height, 1e-6)
        self.retracted_offset_m = max(self.retracted_height, buffers.base_bottom_offset_m)

        leg_target = config["retracted_leg_length_m"]
        if not 0.0 < leg_target < env.max_leg_length:
            raise ValueError("retracted_leg_length_m must be positive and below max_leg_length")
        self.leg_travel = env.max_leg_length - leg_target
        self.excess_buffer = config["base_height_excess_buffer_m"]
        if not 0.0 <= self.excess_buffer < math.inf:
            raise ValueError("base_height_excess_buffer_m must be nonnegative and finite")

        cap_s = config["flight_airtime_cap_s"]
        if not 0.0 < cap_s < math.inf:
            raise ValueError("flight_airtime_cap_s must be positive and finite")
        self.airtime_cap_steps = cap_s / env.dt
        self.airtime_step_score = env.dt / 0.06  # 每 60 ms 一个基准分，与腾空资格独立。

        super().__init__(
            env.num_envs, env.device, env.dt,
            lambda name: getattr(self, "_reward_" + name, None) or getattr(env, "_reward_" + name),
            config["reward_scales"], event_rewards={"death", "flight_airtime"},
        )

    def _get_scale(self, name):
        scale = super()._get_scale(name)
        return scale[self.buffers.mode] if isinstance(scale, torch.Tensor) else scale

    def _reward_airborne_wheel_vel(self):
        """跳跃按轮地接触和轮底净空判定离地。"""
        return self.env._reward_airborne_wheel_vel(self.buffers.wheel_airborne)

    def _reward_tracking_lin_vel(self):
        """全程跟踪指令前向速度。"""
        error = torch.square(self.env.base_lin_vel[:, 0] - self.env.commands[:, 0])
        return torch.exp(-error / self.config["lin_vel_sigma"])

    def _reward_tracking_ang_vel(self):
        """全程跟踪零 yaw 角速度。"""
        error = torch.square(self.env.base_ang_vel[:, 2])
        return torch.exp(-error / self.config["ang_vel_sigma"])

    def _reward_leg_extension_at_limit(self):
        """腿长到限位后，只惩罚目标关节角中继续伸腿的分量。"""
        env = self.env
        front, rear = env.leg_front_joint_indices, env.leg_rear_joint_indices
        actual = env.joint_pos[:, front] - env.joint_pos[:, rear]
        target = env.target_joint_pos[:, front] - env.target_joint_pos[:, rear]
        # sin 的符号给出伸腿方向，角差与 PD 一致，不跨周期折返。
        extension = (actual.sin().sign() * (target - actual)).clamp_min(0.0)
        at_limit = env.leg_length >= env.max_leg_length
        return (at_limit * extension.square()).mean(dim=1)

    # 起跳
    def _target_base_height(self):
        return self.buffers.clearance_target + self.retracted_offset_m

    def _target_takeoff_velocity_sq(self, support_height):
        return 2.0 * self.env.gravity_magnitude * (self._target_base_height() - support_height).clamp_min(0.0)

    def _target_takeoff_velocity(self):
        return self._target_takeoff_velocity_sq(self.buffers.jump_base_height).sqrt()

    def _reward_takeoff_upward_velocity(self):
        """支撑阶段鼓励机身向上运动，达到目标速度后封顶。"""
        vz = self.buffers.base_link_velocity[:, 2]
        target = self._target_takeoff_velocity().clamp_min(1.0)
        return self.buffers.takeoff_gate * (vz / target).clamp(-1.0, 1.0)

    def _reward_takeoff_velocity(self):
        """首次合格腾空时，按末次支撑高度计算所需速度，达标封顶。"""
        b = self.buffers
        cap_sq = self._target_takeoff_velocity_sq(b.takeoff_contact_height)
        score = torch.minimum(b.takeoff_velocity_sq, cap_sq) / cap_sq.clamp_min(1e-6)
        return b.jump_reward_state.just_qualified * score

    # 腾空
    def _reward_flight_airtime(self):
        """首次连续离地逐拍计分，最后一拍只计入上限以内的时长。"""
        b = self.buffers
        eligible = (b.airtime_steps > 0) & (b.jump_invalid < 0.5)
        fraction = (self.airtime_cap_steps - (b.airtime_steps - 1)).clamp(0.0, 1.0)
        return eligible * fraction * self.airtime_step_score

    def _reward_flight_leg_retraction(self):
        """合格腾空上升期，取左右两侧轮底距离和虚拟腿长的最低分。"""
        b = self.buffers
        error = (b.base_to_wheel_bottom - self.retracted_height).abs()
        wheel_score = (1.0 - error / self.height_travel).clamp_min(0.0)
        length_score = ((self.env.max_leg_length - self.env.leg_length) / self.leg_travel).clamp(0.0, 1.0)
        score = torch.minimum(wheel_score, length_score).amin(dim=1)
        rising = b.base_link_velocity[:, 2] > 0.0
        return b.flight_gate * b.jump_reward_state.takeoff_qualified * rising * score

    def _reward_flight_leg_length_asymmetry(self):
        """双轮离地后约束收腿和伸腿同步，首次触地后允许独立缓冲。"""
        return self.buffers.flight_gate * (self.env.leg_length[:, 0] - self.env.leg_length[:, 1]).abs()

    def _reward_flight_height_progress(self):
        """首次合格腾空只奖励新增净空，达标封顶，失稳追回。"""
        state = self.buffers.jump_reward_state
        target = self.buffers.clearance_target.clamp_min(1e-6)
        progress = (state.peak_clearance / target).clamp(0.0, 1.0)
        previous = (state.previous_peak_clearance / target).clamp(0.0, 1.0)
        # 失稳当拍峰值清零，负增量一次性追回先前进度。
        return progress - previous

    def _reward_flight_height_excess(self):
        """只扣机身新增的超高量，收腿抬高轮底不增加扣分。"""
        state = self.buffers.jump_reward_state
        ceiling = self._target_base_height() + self.excess_buffer
        previous = torch.maximum(state.previous_peak_base_height, ceiling)
        return self.buffers.flight_gate * (state.peak_base_height - previous).clamp_min(0.0)

    # 落地与任务结算
    def _reward_landing_base_acceleration(self):
        """首次触地当拍及之后惩罚 base_link 三轴运动加速度平方。"""
        # 不依赖双轮有效支撑或姿态门，单轮/机身先触地和失稳不能免除冲击惩罚。
        return self.buffers.has_landed * self.buffers.base_link_acceleration_sq

    def _reward_landing_stability(self):
        tilt_error = self.env._reward_base_balance()
        # 只抑制 roll/pitch 角速度，保留命令指定的转向。
        angular_error = torch.sum(torch.square(self.env.base_ang_vel[:, :2]), dim=1)
        velocity_error = torch.square(self.buffers.base_link_velocity[:, 2])
        quality = torch.exp(
            -velocity_error / self.config["vertical_vel_sigma"]
            -tilt_error / self.config["tilt_sigma"]
            -angular_error / self.config["ang_vel_sigma"]
        )
        return self.buffers.jump_landing_gate * self.buffers.clearance_reached() * quality

    def _reward_task_success(self):
        # settle_rewards 已在终止判定后结算；负事件追回此前成功奖励，不能再乘资格门。
        return self.buffers.task_success_event

    def _reward_task_failure(self):
        """按首次合格腾空的净空缺额惩罚，落地后站高不能减少失败惩罚。"""
        target = self.buffers.clearance_target.clamp_min(1e-6)
        shortfall = torch.clamp(1.0 - self.buffers.jump_reward_state.peak_clearance / target, 0.0, 1.0)
        return self.buffers.task_failure_event * shortfall
