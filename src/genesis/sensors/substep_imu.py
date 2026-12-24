"""读取当前物理状态的 IMU，同时保留 Genesis 的常规传感器更新。"""

from copy import copy


def read_substep_gyro(imu):
    return read_substep_imu(imu)[1]


def read_substep_acceleration(imu):
    return read_substep_imu(imu)[0]


def read_substep_imu(imu):
    if imu._delay_ts or imu._options.jitter:
        # 已配置后端采样延迟的 IMU 按原有采样周期保持最近一次发布的读数。
        sample = imu.read()
        return sample.lin_acc, sample.ang_vel
    values = _read_current_measurements(imu)
    return values[:, :3], values[:, 3:6]


def _read_current_measurements(imu):
    sensor_type = type(imu)
    metadata = imu._shared_metadata
    raw = metadata.bias.new_empty((metadata.bias.shape[-1], metadata.bias.shape[0]))
    sensor_type._update_raw_data(None, metadata, raw)
    values = raw.T.contiguous()
    sensor_type._apply_transform(metadata, values, None, is_measured=True)

    if metadata.has_any_random_walk:
        # 漂移只随常规传感器时钟推进；子步读数沿用当前漂移。
        values.add_(metadata._cur_random_walk)
        metadata = copy(metadata)
        metadata.has_any_random_walk = False
    sensor_type._apply_hardware_imperfections(metadata, values)
    return values
