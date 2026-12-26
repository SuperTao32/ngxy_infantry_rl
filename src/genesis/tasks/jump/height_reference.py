"""只依赖计时器的目标 base 到轮底平均竖直距离；训练与部署共用，不读取接触状态。"""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch

from .config import MODE_NAMES


def resolve_height_profile(profile: Mapping) -> tuple[tuple[float, ...], float, float, float]:
    """按模式顺序读取助跑高度，并检查伸腿和收腿目标。"""
    heights = profile["approach_height_m"]
    if not isinstance(heights, Mapping) or set(heights) != set(MODE_NAMES):
        raise ValueError(f"height_profile.approach_height_m requires {MODE_NAMES}")
    approach = tuple(float(heights[mode]) for mode in MODE_NAMES)
    extended = float(profile["extended_height_m"])
    retracted = float(profile["retracted_height_m"])
    duration = float(profile["retract_duration_s"])
    if not 0 < retracted <= extended < math.inf:
        raise ValueError("height_profile requires finite 0 < retracted_height_m <= extended_height_m")
    if not all(0 < height <= extended for height in approach):
        raise ValueError("height_profile requires 0 < approach_height_m <= extended_height_m for each mode")
    if not 0 < duration < math.inf:
        raise ValueError("height_profile.retract_duration_s must be positive and finite")
    return approach, extended, retracted, duration


def sample_height_reference(
    elapsed_s: torch.Tensor, *, takeoff_s: float, approach_height_m: float | torch.Tensor,
    extended_height_m: float, retracted_height_m: float, retract_duration_s: float,
) -> torch.Tensor:
    """从各档助跑高度伸腿，再收至共同高度。两段五次插值的端点速度和加速度均为零。"""
    def smoothstep(progress):
        progress = progress.clamp(0.0, 1.0)
        return progress**3 * (10.0 + progress * (-15.0 + 6.0 * progress))

    rise = smoothstep(elapsed_s / takeoff_s)
    fall = smoothstep((elapsed_s - takeoff_s) / retract_duration_s)
    return (approach_height_m + (extended_height_m - approach_height_m) * rise
            - (extended_height_m - retracted_height_m) * fall)
