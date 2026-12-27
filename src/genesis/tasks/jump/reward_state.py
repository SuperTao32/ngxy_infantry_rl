"""首次腾空的连续离地资格和有效净空峰值。"""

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

    def reset(self, mask):
        for value in (self.airborne_steps, self.takeoff_qualified, self.just_qualified, self.peak_clearance,
                      self.pending_peak_clearance, self.previous_peak_clearance):
            value.masked_fill_(mask, 0)

    def update(self, airborne, clearance, invalid):
        # 资格确认前先缓存峰值，间断的离地片段不能拼在一起。
        self.airborne_steps.copy_(torch.where(airborne, self.airborne_steps + 1, 0))
        self.pending_peak_clearance.copy_(torch.where(
            airborne, torch.maximum(self.pending_peak_clearance, clearance), 0.0
        ))
        self.just_qualified.copy_(~self.takeoff_qualified & (self.airborne_steps >= self.min_airborne_steps))
        self.takeoff_qualified.logical_or_(self.just_qualified)

        # 仅首次腾空刷新峰值。保留清零前的值，让进度奖励在失稳当拍自动追回。
        self.previous_peak_clearance.copy_(self.peak_clearance)
        self.peak_clearance.copy_(torch.where(
            airborne & self.takeoff_qualified,
            torch.maximum(self.peak_clearance, self.pending_peak_clearance), self.peak_clearance,
        ))
        self.peak_clearance.masked_fill_(invalid, 0.0)
