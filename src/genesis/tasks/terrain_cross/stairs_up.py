"""普通行驶上台阶的起步命令和首级台沿奖励。"""

import math

import torch

from ...utils.tensor_utils import as_range_tensors, sample_uniform


class StairsUpApproach:
    """每回合独立抽取对齐后的等待时间和逐档加速间隔。零间隔表示直接给目标速度。"""

    def __init__(self, env, config):
        self.dt = env.dt
        self.wait_steps = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self.remaining = torch.zeros_like(self.wait_steps)
        self.interval_steps = torch.zeros_like(self.wait_steps)
        self.increment = env.commands.new_zeros(env.num_envs)
        self.configure(config)

    def configure(self, config):
        self.lower, self.upper = as_range_tensors(
            [config["wait_range_s"], config["increment_interval_range_s"]], 2,
            "stairs_up.approach", device=self.increment.device, dtype=self.increment.dtype,
        )
        self.no_wait = float(config["no_wait_probability"])
        self.direct = float(config["direct_speed_probability"])
        self.speed_increment = float(config["speed_increment_m_s"])
        if (self.lower[0] < 0 or self.lower[1] <= 0 or not 0 < self.speed_increment < math.inf
                or not 0 <= self.no_wait <= 1 or not 0 <= self.direct <= 1):
            raise ValueError("stairs_up.approach requires nonnegative wait, positive interval/increment and probabilities in [0, 1]")

    def reset(self, mask, assigned):
        for value in (self.wait_steps, self.remaining, self.interval_steps, self.increment):
            value[mask] = 0
        ids = (mask & assigned).nonzero(as_tuple=True)[0]
        if not ids.numel():
            return
        times = sample_uniform(self.lower, self.upper, (ids.numel(),))
        wait, interval = (times / self.dt).round().long().unbind(1)
        immediate, direct = torch.rand_like(times).unbind(1)
        wait = wait.masked_fill(immediate < self.no_wait, 0)
        self.wait_steps[ids] = wait
        self.remaining[ids] = wait
        self.interval_steps[ids] = interval.clamp_min(1).masked_fill(direct < self.direct, 0)
        self.increment[ids] = self.speed_increment

    def update(self, can_start):
        # 对齐成功的下一拍才开始消耗等待时间。最后一拍仍属等待，下一条命令才放行。
        waiting = self.remaining > 0
        self.remaining.sub_((can_start & waiting).long())
        return can_start & ~waiting

    def apply_commands(self, commands, buffers, available):
        # 部分环境 reset 时同一拍可能重复写命令，进度只读取实际越障步数。
        selected = available & buffers.assigned & ~buffers.success
        ramping = selected & (self.interval_steps > 0)
        level = 1 + buffers.elapsed_steps // self.interval_steps.clamp_min(1)
        speed = torch.minimum(commands[:, 0], self.increment * level)
        commands[:, 0] = torch.where(ramping, speed, commands[:, 0])
        commands[:, :2].masked_fill_((selected & (self.remaining > 0))[:, None], 0.)


class StairsUpEdge:
    """双腿后摆按同拍较小值计纪录，双轮净空按各自首次正向过沿的较小值结算。"""

    def __init__(self, env, config):
        self.configure(config)
        self.best_swing = env.commands.new_zeros(env.num_envs)
        self.swing_delta = torch.zeros_like(self.best_swing)
        self.clearance = torch.zeros_like(self.best_swing)
        self.prev_depth = env.commands.new_zeros((env.num_envs, 2))
        self.prev_gap = torch.zeros_like(self.prev_depth)
        self.first_gap = torch.zeros_like(self.prev_depth)
        self.crossed = torch.zeros_like(self.prev_depth, dtype=torch.bool)

    def configure(self, config):
        self.swing_target = math.radians(float(config["backswing_target_deg"]))
        self.gap_target = float(config["clearance_target_m"])
        if not (0 < self.swing_target <= math.pi and 0 < self.gap_target < math.inf):
            raise ValueError("stairs_up.traversal requires backswing in (0, 180] degrees and positive finite clearance")

    def reset(self, mask):
        for value in (self.best_swing, self.swing_delta, self.clearance,
                      self.prev_depth, self.prev_gap, self.first_gap, self.crossed):
            value[mask] = 0

    def update(self, env, wheels, steps, active, valid, above_step):
        # 基座已上台、双轮尚未全部越沿。后摆为正，前摆或仅单侧后摆不给分。
        at_edge = valid & above_step
        swing = (env.leg_angle.amin(dim=1) / self.swing_target).clamp(0., 1.)
        self.swing_delta.copy_(torch.where(at_edge, (swing - self.best_swing).clamp_min(0.), 0.))
        self.best_swing.add_(self.swing_delta)

        # 台沿处的轮底高度在相邻控制拍间插值，避免用过沿后继续上升的高度冒充净空。
        depth = wheels[..., 0] - env.terrain_spawn_centers[:, :1] - steps[:, :1]
        gap = wheels[..., 2] - env.wheel_radius - steps[:, 2:3]
        # 越障期间即使首次穿越无效，也不能退回重刷该轮的净空。
        crossing = active[:, None] & (self.prev_depth < 0) & (depth >= 0) & ~self.crossed
        fraction = (-self.prev_depth / (depth - self.prev_depth).clamp_min(1e-8)).clamp(0., 1.)
        at_crossing = torch.lerp(self.prev_gap, gap, fraction)
        self.first_gap.copy_(torch.where(crossing & valid[:, None], at_crossing, self.first_gap))
        self.crossed.logical_or_(crossing)
        both = valid & crossing.any(dim=1) & self.crossed.all(dim=1) & (depth >= 0).all(dim=1)
        score = (self.first_gap.amin(dim=1) / self.gap_target).clamp(0., 1.)
        self.clearance.copy_(torch.where(both, score, 0.))
        self.prev_depth.copy_(depth)
        self.prev_gap.copy_(gap)
