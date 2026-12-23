import math
from collections.abc import Mapping

import torch


DEFAULT_TRACKING_GATE_CFG = {
    "height_full_error": 0.02,
    "height_zero_error": 0.05,
    "attitude_full_angle_deg": 5.0,
    "attitude_zero_angle_deg": 12.0,
    "floor": 0.10,
}


def merge_tracking_gate_config(current: Mapping | None, values: Mapping) -> dict[str, float]:
    """合并并校验一组可由课程阶段局部覆盖的门控参数。"""
    unknown = set(values).difference(DEFAULT_TRACKING_GATE_CFG)
    if unknown:
        raise KeyError(f"Unsupported tracking-gate keys: {sorted(unknown)}")

    updated = dict(DEFAULT_TRACKING_GATE_CFG)
    updated.update(current or {})
    updated.update({name: float(value) for name, value in values.items()})

    if not 0.0 <= updated["height_full_error"] < updated["height_zero_error"]:
        raise ValueError("tracking gate height errors must satisfy 0 <= full < zero")
    if not 0.0 <= updated["attitude_full_angle_deg"] < updated["attitude_zero_angle_deg"]:
        raise ValueError("tracking gate attitude angles must satisfy 0 <= full < zero")
    if not 0.0 <= updated["floor"] <= 1.0:
        raise ValueError("tracking gate floor must be in [0, 1]")

    return updated


def smooth_gate(error: torch.Tensor, full_threshold: float, zero_threshold: float) -> torch.Tensor:
    """C1 连续门控：误差不超过 full 时为 1，达到 zero 时平滑降为 0。"""
    normalized = ((error - full_threshold) / (zero_threshold - full_threshold)).clamp(0.0, 1.0)
    return 1.0 - normalized * normalized * (3.0 - 2.0 * normalized)


class AccelerationGate:
    """用每个执行器近期的双向加速度估计持续抖动。"""

    def __init__(self, config, joint_vel, wheel_vel, dt):
        time_constant = float(config["time_constant_s"])
        joint_scale = float(config["joint_scale_rad_s2"])
        wheel_scale = float(config["wheel_scale_rad_s2"])
        if not all(math.isfinite(value) and value > 0.0 for value in (time_constant, joint_scale, wheel_scale)):
            raise ValueError("Acceleration gate scales and time constant must be finite and positive")

        num_envs, num_joints = joint_vel.shape
        num_wheels = wheel_vel.shape[1]
        self._inverse_step_scale = joint_vel.new_tensor(
            [1.0 / (dt * joint_scale)] * num_joints + [1.0 / (dt * wheel_scale)] * num_wheels
        )
        self._alpha = -math.expm1(-dt / time_constant)
        self._previous_velocity = joint_vel.new_zeros((num_envs, num_joints + num_wheels))
        self._positive_acceleration = torch.zeros_like(self._previous_velocity)
        self._negative_acceleration = torch.zeros_like(self._previous_velocity)

    def update(self, joint_vel, wheel_vel):
        velocity = torch.cat((joint_vel, wheel_vel), dim=1)
        acceleration = (velocity - self._previous_velocity) * self._inverse_step_scale
        self._previous_velocity.copy_(velocity)
        # 限制单拍的贡献，避免一次撞击压过整段历史。
        acceleration.nan_to_num_(nan=0.0).clamp_(-1.0, 1.0)
        self._positive_acceleration.lerp_(acceleration.clamp_min(0.0), self._alpha)
        self._negative_acceleration.lerp_((-acceleration).clamp_min(0.0), self._alpha)
        # 单向加速时一侧接近零；同一执行器反复换向才抬高两侧。
        oscillation = 2.0 * torch.minimum(self._positive_acceleration, self._negative_acceleration).amax(dim=1)
        return smooth_gate(oscillation, 0.2, 0.55)

    def reset(self, env_ids):
        # 物理 reset 同时将腿关节和轮子的初始速度清零。
        self._previous_velocity[env_ids] = 0.0
        self._positive_acceleration[env_ids] = 0.0
        self._negative_acceleration[env_ids] = 0.0
