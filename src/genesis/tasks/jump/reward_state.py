"""首次腾空的连续离地资格、有效净空和机身高度峰值。"""

import math

import torch


class JumpRewardState:
    def __init__(self, num_envs, *, dt, min_airborne_time_s, device, dtype):
        self.min_airborne_steps = max(1, math.ceil(min_airborne_time_s / dt - 1e-9))
        self.airborne_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.takeoff_qualified = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.just_qualified = torch.zeros_like(self.takeoff_qualified)
        self.peak_clearance = torch.zeros(num_envs, dtype=dtype, device=device)
        self.pending_peak_clearance = torch.zeros_like(self.peak_clearance)
        self.previous_peak_clearance = torch.zeros_like(self.peak_clearance)
        self.peak_base_height = torch.zeros_like(self.peak_clearance)
        self.pending_peak_base_height = torch.zeros_like(self.peak_clearance)
        self.previous_peak_base_height = torch.zeros_like(self.peak_clearance)

    def reset(self, mask):
        for value in (self.airborne_steps, self.takeoff_qualified, self.just_qualified, self.peak_clearance,
                      self.pending_peak_clearance, self.previous_peak_clearance,
                      self.peak_base_height, self.pending_peak_base_height, self.previous_peak_base_height):
            value.masked_fill_(mask, 0)

    def update(self, airborne, clearance, base_height, invalid):
        self.airborne_steps.copy_(torch.where(airborne, self.airborne_steps + 1, 0))
        self.just_qualified.copy_(~self.takeoff_qualified & (self.airborne_steps >= self.min_airborne_steps))
        self.takeoff_qualified.logical_or_(self.just_qualified)

        # 资格确认前缓存本段连续离地的峰值。最低点与机身原点可能在不同时刻达到最高点。
        qualified = airborne & self.takeoff_qualified
        for current, pending, peak, previous in (
            (clearance, self.pending_peak_clearance, self.peak_clearance, self.previous_peak_clearance),
            (base_height, self.pending_peak_base_height, self.peak_base_height, self.previous_peak_base_height),
        ):
            pending.copy_(torch.where(airborne, torch.maximum(pending, current), 0.0))
            previous.copy_(peak)
            peak.copy_(torch.where(qualified, torch.maximum(peak, pending), peak))
            peak.masked_fill_(invalid, 0.0)
