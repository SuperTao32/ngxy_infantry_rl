"""平地跳和跳台共用的跳跃奖励。"""

import math

import torch

from ...reward_buffer import RewardBuffer


class JumpRewards(RewardBuffer):
    def __init__(self, env, buffers, config):
        self.env, self.buffers, self.config = env, buffers, config
        # 弹道速度需要 base 原点的目标高度，按收腿后最低点到原点的距离换算。
        self.retracted_offset_m = max(config["height_profile"]["retracted_height_m"], buffers.base_bottom_offset_m)
        # 旧存档没有离地速度奖励，加载时仍使用其原有的奖励列表。
        velocity_cap = float(config.get("takeoff_velocity_cap_m_s", 3.0))
        if not 0.0 < velocity_cap < math.inf:
            raise ValueError("takeoff_velocity_cap_m_s must be positive and finite")
        self.takeoff_velocity_cap_sq = velocity_cap ** 2
        super().__init__(
            env.num_envs, env.device, env.dt,
            lambda name: getattr(self, "_reward_" + name, None) or getattr(env, "_reward_" + name),
            config["reward_scales"], event_rewards={"death"},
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

    def _reward_flight_height_excess(self):
        """首次合格腾空只扣新增超高；下降不重复扣罚，失稳不退回已扣部分。"""
        state = self.buffers.jump_reward_state
        ceiling = self.buffers.clearance_target + self.config["clearance_excess_buffer_m"]
        current = (state.peak_clearance - ceiling).clamp_min(0.0)
        previous = (state.previous_peak_clearance - ceiling).clamp_min(0.0)
        excess = (current - previous).clamp_min(0.0)
        return self.buffers.flight_gate * excess / self.buffers.clearance_target.clamp_min(1e-6)

    def _target_takeoff_velocity(self):
        """按当前支撑高度到目标 base 高度的差值计算弹道起跳速度。"""
        base_target = self.buffers.clearance_target + self.retracted_offset_m
        remaining_height = (base_target - self.buffers.jump_base_height).clamp_min(0.0)
        return torch.sqrt(2.0 * self.env.gravity_magnitude * remaining_height)

    def _reward_takeoff_upward_velocity(self):
        """支撑期提供连续反馈，达到参考速度后封顶。"""
        target = self._target_takeoff_velocity().clamp_min(1.0)
        progress = torch.clamp(self.buffers.base_link_velocity[:, 2] / target, min=-1.0, max=1.0)
        return self.buffers.takeoff_gate * progress

    def _reward_takeoff_velocity(self):
        """首次连续腾空达标时发放，离地速度独立于支撑期的弹道参考速度计分。"""
        score = (self.buffers.takeoff_velocity_sq / self.takeoff_velocity_cap_sq).clamp_max(1.0)
        return self.buffers.jump_reward_state.just_qualified * score

    def _reward_flight_leg_retraction(self):
        """合格腾空上升期按两侧轮底分别计分，下降时留出伸腿缓冲时间。"""
        profile = self.config["height_profile"]
        target = profile["retracted_height_m"]
        travel = max(profile["extended_height_m"] - target, 1e-6)
        error = (self.buffers.base_to_wheel_bottom - target).abs()
        score = (1.0 - error / travel).clamp_min(0.0).mean(dim=1)
        rising = self.buffers.base_link_velocity[:, 2] > 0.0
        return self.buffers.flight_gate * self.buffers.jump_reward_state.takeoff_qualified * rising * score

    def _reward_flight_height_progress(self):
        """首次合格腾空只奖励新增净空，达标封顶，失稳追回。"""
        state = self.buffers.jump_reward_state
        target = self.buffers.clearance_target.clamp_min(1e-6)
        progress = (state.peak_clearance / target).clamp(0.0, 1.0)
        previous = (state.previous_peak_clearance / target).clamp(0.0, 1.0)
        # 失稳当拍峰值清零，负增量一次性追回先前进度。
        return progress - previous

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

    def _reward_leg_extension_at_limit(self):
        """实测腿长到限位后，惩罚实际下发目标中继续伸腿的电机角差（rad²）。"""
        actual_separation = (
            self.env.joint_pos[:, self.env.leg_front_joint_indices] - self.env.joint_pos[:, self.env.leg_rear_joint_indices]
        )
        target_separation = (
            self.env.target_joint_pos[:, self.env.leg_front_joint_indices]
            - self.env.target_joint_pos[:, self.env.leg_rear_joint_indices]
        )
        # sin 的符号对应虚拟腿长增加的方向；目标误差不 wrap，与 PD 一致。
        # 不能比较两者绝对值：跨过零点的收腿目标可能具有更大的绝对角差。
        extension_error = torch.clamp(
            torch.sign(torch.sin(actual_separation)) * (target_separation - actual_separation), min=0.0,
        )
        at_limit = self.env.leg_length >= self.env.max_leg_length
        return torch.mean(at_limit * torch.square(extension_error), dim=1)

    def _reward_task_success(self):
        # settle_rewards 已在终止判定后结算；负事件追回此前成功奖励，不能再乘资格门。
        return self.buffers.task_success_event

    def _reward_task_failure(self):
        """按首次合格腾空的净空缺额惩罚，落地后站高不能减少失败惩罚。"""
        target = self.buffers.clearance_target.clamp_min(1e-6)
        shortfall = torch.clamp(1.0 - self.buffers.jump_reward_state.peak_clearance / target, 0.0, 1.0)
        return self.buffers.task_failure_event * shortfall
