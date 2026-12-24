"""从 IMU 比力和角速度估计传感器坐标系内的单位重力方向。"""

import math

import torch
from torch.nn.functional import normalize


def build_imu_gravity_estimator(obs_cfg, reference, gravity_magnitude):
    if not obs_cfg.get("imu_projected_gravity", False):
        return None
    imu_cfg = obs_cfg.get("imu", {})
    estimator = imu_cfg.get("gravity_estimator", "complementary")
    if estimator == "mahony":
        return InfantryMahonyGravity(reference, imu_cfg.get("euler_zero_deg", (0.0, 0.0)))
    if estimator == "complementary":
        return ImuGravityEstimator(reference, gravity_magnitude)
    raise ValueError(f"Unknown IMU gravity estimator: {estimator}")


class ImuGravityEstimator:
    def __init__(self, angular_velocity, gravity_magnitude):
        self.direction = torch.zeros_like(angular_velocity)
        self.initialized = torch.zeros_like(angular_velocity[:, :1], dtype=torch.bool)
        self.gravity_magnitude = gravity_magnitude
        self.reset(slice(None))

    def reset(self, env_ids):
        self.direction[env_ids] = self.direction.new_tensor((0.0, 0.0, -1.0))
        self.initialized[env_ids] = False

    def update(self, acceleration, angular_velocity, dt, *, sample_valid=None):
        if sample_valid is not None:
            acceleration = torch.where(sample_valid[:, None], acceleration, 0.0)
            angular_velocity = torch.where(sample_valid[:, None], angular_velocity, 0.0)

        # 固定的世界向量在传感器坐标系中的导数为 -ω × g。
        angular_velocity = torch.where(torch.isfinite(angular_velocity).all(dim=-1, keepdim=True), angular_velocity, 0.0)
        predicted = normalize(self.direction - dt * torch.linalg.cross(angular_velocity, self.direction), dim=-1)

        # 静止时加速度计测得与重力反向的比力。偏离 1 g 越远，越依赖陀螺仪。
        magnitude = torch.linalg.vector_norm(acceleration, dim=-1, keepdim=True)
        tolerance = max(0.25 * self.gravity_magnitude, 1e-6)
        confidence = (1.0 - (magnitude - self.gravity_magnitude).abs() / tolerance).clamp(0.0, 1.0)
        usable = (magnitude > 1e-6) & (confidence > 0.0)
        measured = torch.where(usable, -acceleration / magnitude.clamp_min(1e-6), predicted)
        gain = torch.where(self.initialized, -math.expm1(-dt / 0.2) * confidence, 1.0)
        fused = predicted.lerp(measured, torch.where(usable, gain, 0.0))
        self.direction.copy_(torch.where(fused.norm(dim=-1, keepdim=True) > 1e-6, normalize(fused, dim=-1), predicted))
        self.initialized.logical_or_(usable)
        return self.direction


class InfantryMahonyGravity:
    """底盘 BMI088 的 Mahony 解算和 RL_ctrl 的水平零点与轴转换。"""

    def __init__(self, reference, euler_zero_deg):
        self.quat = reference.new_empty((reference.shape[0], 4))
        self.initialized = torch.zeros_like(reference[:, :1], dtype=torch.bool)
        zero_x, zero_y = map(math.radians, euler_zero_deg)
        if not math.isfinite(zero_x) or not math.isfinite(zero_y):
            raise ValueError("IMU Euler zero offsets must be finite")
        self.zero_x, self.zero_y = zero_x, zero_y

        # 水平标定的原始欧拉角作为仿真板的名义安装倾角。传感器轴转到底盘轴为 (Y, -X, Z)。
        cx, sx = math.cos(zero_x), math.sin(zero_x)
        cy, sy = math.cos(zero_y), math.sin(zero_y)
        self.sensor_to_body = reference.new_tensor([
            [0.0, cx, -sx],
            [-cy, -sy * sx, -sy * cx],
            [-sy, cy * sx, cy * cx],
        ])
        self.body_to_policy_gyro = self.sensor_to_body @ reference.new_tensor([
            [0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0],
        ])
        cx, sx = math.cos(zero_x / 2), math.sin(zero_x / 2)
        cy, sy = math.cos(zero_y / 2), math.sin(zero_y / 2)
        self.level_quat = reference.new_tensor([cy * cx, cy * sx, sy * cx, -sy * sx])
        self.reset(slice(None))

    def reset(self, env_ids):
        self.quat[env_ids] = self.level_quat
        self.initialized[env_ids] = False

    def policy_gyro(self, gyro):
        return gyro @ self.body_to_policy_gyro

    @property
    def direction(self):
        w, x, y, z = self.quat.unbind(dim=-1)
        pitch = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x.square() + y.square())) - self.zero_x
        roll = self.zero_y - torch.asin((2 * (w * y - z * x)).clamp(-1.0, 1.0))
        cos_roll = torch.cos(roll)
        return torch.stack((-torch.sin(pitch) * cos_roll, torch.sin(roll), -torch.cos(pitch) * cos_roll), dim=-1)

    def update(self, acceleration, angular_velocity, dt, *, sample_valid=None):
        acceleration = acceleration @ self.sensor_to_body
        angular_velocity = angular_velocity @ self.sensor_to_body
        valid_acc = torch.isfinite(acceleration).all(dim=-1, keepdim=True)
        valid_gyro = torch.isfinite(angular_velocity).all(dim=-1, keepdim=True)
        if sample_valid is not None:
            valid_acc = valid_acc & sample_valid[:, None]
            valid_gyro = valid_gyro & sample_valid[:, None]
        acceleration = torch.where(valid_acc, acceleration, 0.0)
        gyro = torch.where(valid_gyro, angular_velocity, 0.0)

        # BMI088 上电时用第一帧加速度初始化原始 IMU 的 pitch，roll 和 yaw 从零开始。
        magnitude = torch.linalg.vector_norm(acceleration, dim=-1, keepdim=True)
        has_acceleration = magnitude > 1e-6
        ax, _, az = acceleration.unbind(dim=-1)
        half_pitch = 0.5 * torch.atan2(-ax, az)
        zeros = torch.zeros_like(half_pitch)
        initial_quat = torch.stack((torch.cos(half_pitch), zeros, torch.sin(half_pitch), zeros), dim=-1)
        quat = torch.where(has_acceleration & ~self.initialized, initial_quat, self.quat)
        self.initialized.logical_or_(has_acceleration)

        w, x, y, z = quat.unbind(dim=-1)
        half_up = torch.stack((x * z - w * y, w * x + y * z, w.square() + z.square() - 0.5), dim=-1)
        specific_force = torch.where(has_acceleration, acceleration / magnitude.clamp_min(1e-6), 0.0)
        # 真机 twoKp=0.70、twoKi=0，最终 scale 恒为 1。
        omega = (gyro + 0.70 * torch.linalg.cross(specific_force, half_up)) * (0.5 * dt)
        vector = quat[:, 1:]
        derivative = torch.cat((-(vector * omega).sum(dim=-1, keepdim=True),
                                quat[:, :1] * omega + torch.linalg.cross(vector, omega)), dim=-1)
        self.quat.copy_(normalize(quat + derivative, dim=-1))
