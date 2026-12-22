"""SysID 离线低通滤波，时间单位为秒。"""

import numpy as np


def align_sample_grid(t, sample_rate_hz, path, *, tolerance_s=None):
    """校验相对时间戳并按采样序号对齐，默认容差为 1 ms 与半周期中的较小值。"""
    if not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive and finite")
    half_period = 0.5 / sample_rate_hz
    if tolerance_s is None:
        tolerance_s = min(0.001, half_period)
    if not 0 <= tolerance_s <= half_period:
        raise ValueError("timestamp_grid_tolerance_s must be between zero and half a sample period")
    grid = np.arange(len(t)) / sample_rate_hz
    error = np.max(np.abs(t - grid))
    if error > tolerance_s + 1e-9:
        raise ValueError(
            f"{path}: 时间戳偏离 {sample_rate_hz:g} Hz 网格 {error * 1000:.3f} ms，"
            "请检查丢帧或采样率"
        )
    return grid


def lowpass(t, values, sample_rate_hz=500.0, cutoff_hz=50.0):
    """四阶 Butterworth 双向零相位滤波；cutoff_hz=None 关闭。

    沿第 0 维（时间）滤波，要求等间隔采样；允许 5% 时间戳抖动。
    """
    values = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("filter input contains NaN or infinity")
    if cutoff_hz is None:
        return values.copy()
    if not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive and finite")
    if not np.isfinite(cutoff_hz) or not 0 < cutoff_hz < sample_rate_hz / 2:
        raise ValueError("filter_cutoff_hz must be between 0 and sample_rate_hz / 2")
    t = np.asarray(t, dtype=float)
    if t.ndim != 1 or values.ndim == 0 or len(t) != len(values):
        raise ValueError("filter timestamps must match signal length")
    if len(t) <= 15:
        raise ValueError("zero-phase filtering requires at least 16 samples")
    if not np.all(np.isfinite(t)) or not np.allclose(
        np.diff(t), 1.0 / sample_rate_hz, rtol=0.05, atol=1e-9
    ):
        raise ValueError("timestamps must be uniformly sampled at sample_rate_hz (5% tolerance)")
    from scipy.signal import butter, sosfiltfilt

    sos = butter(4, cutoff_hz, fs=sample_rate_hz, output="sos")
    return sosfiltfilt(sos, values, axis=0)
