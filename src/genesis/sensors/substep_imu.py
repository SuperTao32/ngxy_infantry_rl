"""读取当前物理状态的 IMU，同时保留 Genesis 的常规传感器更新。"""

from copy import copy

import torch


def read_substep_gyro(imu):
    return read_substep_imu(imu)[1]


def read_static_imu(imu, specific_force):
    """摆放姿态后求解器仍保留上一拍加速度。用静止比力和零角速度生成测量。"""
    values = torch.zeros_like(imu._shared_metadata.bias)
    values[:, :3] = specific_force
    _apply_measurement_errors(imu, values)
    return values[:, :3], values[:, 3:6]


def read_substep_imu(imu):
    if imu._delay_ts or imu._options.jitter:
        # 已配置后端采样延迟的 IMU 按原有采样周期保持最近一次发布的读数。
        sample = imu.read()
        return sample.lin_acc, sample.ang_vel
    sensor_type = type(imu)
    metadata = imu._shared_metadata
    raw = metadata.bias.new_empty((metadata.bias.shape[-1], metadata.bias.shape[0]))
    sensor_type._update_raw_data(None, metadata, raw)
    values = raw.T.contiguous()
    sensor_type._apply_transform(metadata, values, None, is_measured=True)
    _apply_measurement_errors(imu, values)
    return values[:, :3], values[:, 3:6]


def _apply_measurement_errors(imu, values):
    metadata = imu._shared_metadata

    if metadata.has_any_random_walk:
        # 漂移只随常规传感器时钟推进；子步读数沿用当前漂移。
        values.add_(metadata._cur_random_walk)
        metadata = copy(metadata)
        metadata.has_any_random_walk = False
    type(imu)._apply_hardware_imperfections(metadata, values)
