"""读取当前物理状态的 IMU，同时保留 Genesis 的常规传感器更新。"""

from copy import copy

import torch


def read_static_gyro(imu):
    """摆放姿态后的真实角速度为零，保留当前陀螺仪误差。"""
    values = torch.zeros_like(imu._shared_metadata.bias)
    _apply_measurement_errors(imu, values)
    return values[:, 3:6]


def read_substep_gyro(imu):
    """读取当前子步的角速度，沿用控制步的陀螺仪漂移。"""
    sensor_type = type(imu)
    metadata = imu._shared_metadata
    raw = metadata.bias.new_empty((metadata.bias.shape[-1], metadata.bias.shape[0]))
    sensor_type._update_raw_data(None, metadata, raw)
    values = raw.T.contiguous()
    sensor_type._apply_transform(metadata, values, None, is_measured=True)
    _apply_measurement_errors(imu, values)
    return values[:, 3:6]


def _apply_measurement_errors(imu, values):
    metadata = imu._shared_metadata

    if metadata.has_any_random_walk:
        # 漂移只随常规传感器时钟推进；子步读数沿用当前漂移。
        values.add_(metadata._cur_random_walk)
        metadata = copy(metadata)
        metadata.has_any_random_walk = False
    type(imu)._apply_hardware_imperfections(metadata, values)
