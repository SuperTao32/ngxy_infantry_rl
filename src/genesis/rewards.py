"""环境自身的 locomotion 奖励项。

这里只描述“测量什么”，正负号和相对权重全部留在根 ``config.py`` 配置中。拆成
mixin 后，环境文件可以专注于仿真状态、动作和 reset 数据流。
"""

import torch


class LocomotionRewards:
    def _standing_command_mask(self):
        # 只由命令决定，避免实际漂移后退出静止约束；高度命令不参与判定。
        return (
            (self.commands[:, 0].abs() < self.reward_cfg.get("standing_lin_vel_threshold", 0.02))
            & (self.commands[:, 1].abs() < self.reward_cfg.get("standing_ang_vel_threshold", 0.02))
        )

    def _tracking_sigma(self):
        moving_sigma = self.reward_cfg["tracking_sigma"]
        # 旧 checkpoint 缺少此配置时保持原来的跟踪容差。
        return torch.where(
            self._standing_command_mask(),
            self.reward_cfg.get("standing_tracking_sigma", moving_sigma),
            moving_sigma,
        )

    def _reward_tracking_lin_vel(self):
        return torch.square(self.base_lin_vel[:, 0] - self.commands[:, 0])

    def _reward_tracking_ang_vel(self):
        return torch.square(self.base_ang_vel[:, 2] - self.commands[:, 1])

    def _reward_gated_tracking_lin_vel(self):
        error = torch.square(self.base_lin_vel[:, 0] - self.commands[:, 0])
        return self.tracking_gate * torch.exp(-error / self._tracking_sigma())

    def _reward_gated_tracking_ang_vel(self):
        error = torch.square(self.base_ang_vel[:, 2] - self.commands[:, 1])
        return self.tracking_gate * torch.exp(-error / self._tracking_sigma())

    def _reward_standing_drift(self):
        """静止命令下的水平 L1 漂移；保留平衡死区，不乘姿态/高度 gate。"""
        excess_speed = torch.clamp_min(
            self.base_lin_vel[:, :2].abs() - self.reward_cfg.get("standing_drift_deadband", 0.01), 0.0
        )
        return self._standing_command_mask() * excess_speed.sum(dim=1)

    def _reward_base_balance(self):
        # 小角度下约等于倾角平方，倒立时也有惩罚。
        return 2.0 * (1.0 + self.projected_gravity[:, 2]).clamp(0.0, 2.0)

    def _reward_leg_symmetry(self):
        return torch.square(self.leg_angle[:, 0] - self.leg_angle[:, 1])

    def _reward_leg_symmetry_bonus(self):
        error = torch.square(self.leg_angle[:, 0] - self.leg_angle[:, 1])
        return torch.exp(-error / 0.04)

    def _reward_base_height(self):
        # base_height 是机身世界 z 减去当前位置地面 z；在坡面和起伏路面上
        # 不应把地形自身的海拔变化算成跟踪误差。
        return torch.square(self.base_height - self.commands[:, 2])

    def _reward_height_gate(self):
        # 高度奖励由高度误差和执行器抖动共同门控。
        return self.height_gate

    def _reward_joint_vel(self):
        return torch.sum(torch.square(self.joint_vel), dim=1)

    def _reward_dof_acc(self):
        dof_vel = torch.cat((self.joint_vel, self.wheel_vel), dim=-1)
        return ((dof_vel - self.last_dof_vel) / self.dt).square().sum(dim=-1)

    def _reward_ang_vel_xy(self):
        return self.base_ang_vel[:, :2].square().sum(dim=-1)

    def _motor_torque_rate(self, motor_slice, torque_limit):
        delta = self.motor_torque[:, motor_slice] - self.last_motor_torque[:, motor_slice]
        # 零限幅的电机始终施加零力矩，保留零惩罚并避免除零。
        normalizer = torch.where(torque_limit == 0.0, 1.0, torque_limit)
        return (delta / normalizer).square().sum(dim=-1)

    def _reward_joint_torque_rate(self):
        return self._motor_torque_rate(slice(self.num_joints), self.joint_force_limit)

    def _reward_wheel_torque_rate(self):
        return self._motor_torque_rate(slice(self.num_joints, None), self.wheel_force_limit)

    def _reward_leg_torque_limits(self):
        """对各腿电机的 20 N·m 力矩超限量做平方求和。"""
        leg_torque = self.robot.get_dofs_control_force(self.joints_dof_idx)
        return (leg_torque.abs() - 20.0).clamp_min(0.0).square().sum(dim=-1)

    def _reward_leg_action_rate(self):
        """惩罚相邻控制拍的腿部动作变化，抑制逐拍反向振荡。"""
        delta = self.actions[:, :self.num_joints] - self.last_actions[:, :self.num_joints]
        return torch.sum(delta.square(), dim=1)

    def _reward_wheel_action_rate(self):
        wheel = slice(self.num_joints, self.num_joints + self.num_wheels)
        delta = self.actions[:, wheel] - self.last_actions[:, wheel]
        return torch.sum(delta.square(), dim=1)

    def _action_acc_l2(self, action_slice):
        """累计三拍策略输出的二阶差分；复位后等三拍有效动作再计入。"""
        current = self.actions[:, action_slice]
        previous = self.last_actions[:, action_slice]
        second_previous = self.second_last_actions[:, action_slice]
        delta = current - 2.0 * previous + second_previous
        return torch.where(self.action_history_steps >= 3, delta.square().sum(dim=1), 0.0)

    def _reward_leg_action_acc(self):
        return self._action_acc_l2(slice(self.num_joints))

    def _reward_wheel_action_acc(self):
        return self._action_acc_l2(slice(self.num_joints, self.num_joints + self.num_wheels))

    def _reward_wheel_airborne(self):
        """按未接触地面的轮子数量惩罚离地：双轮接触为 0，单轮/双轮离地为 1/2。"""
        return torch.sum(1.0 - self.wheel_contact, dim=1)

    def _reward_airborne_wheel_vel(self, airborne=None):
        """逐轮累计离地时实际角速度的平方。"""
        if airborne is None:
            airborne = self.wheel_contact <= 0.5
        return torch.where(airborne, self.wheel_vel.square(), 0.0).sum(dim=1)

    def _reward_base_contact(self):
        """基座或任一腿部 link 碰撞时逐拍惩罚，多 link 同时接触只计一次。"""
        return self.base_contact

    def _reward_alive(self):
        return self.alive_gate

    def _reward_death(self):
        return self.terminated_buf.to(dtype=self.reward_buf.dtype)
