"""在 CUDA 上批量执行 MuJoCo 单铰链模型对应的标量动力学。"""

from contextlib import nullcontext

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _population_loss(
    candidates, samples, offsets, initial, losses,
    count: tl.constexpr, block_size: tl.constexpr,
    effort_limit: tl.constexpr, stall_torque: tl.constexpr, torque_speed_slope: tl.constexpr,
    friction_time: tl.constexpr, impedance: tl.constexpr, impedance_width: tl.constexpr,
    position_weight: tl.constexpr, velocity_weight: tl.constexpr, torque_weight: tl.constexpr,
):
    lane = tl.program_id(0) * block_size + tl.arange(0, block_size)
    trial = tl.program_id(1)
    valid = lane < count
    first = tl.load(offsets + trial)
    last = tl.load(offsets + trial + 1) - 1
    load_inertia = tl.load(initial + 2 * trial)
    inertia = tl.load(candidates + lane, valid, 1.0) + load_inertia
    damping = tl.load(candidates + count + lane, valid, 0.0)
    friction = tl.load(candidates + 2 * count + lane, valid, 0.0)
    time_constant = tl.load(candidates + 3 * count + lane, valid, 0.0)
    gain = tl.load(candidates + 4 * count + lane, valid, 1.0)

    position = tl.full((block_size,), 0.0, tl.float64) + tl.load(samples + 6 * first)
    velocity = tl.full((block_size,), 0.0, tl.float64) + tl.load(samples + 6 * first + 1)
    torque = tl.full((block_size,), 0.0, tl.float64) + tl.load(initial + 2 * trial + 1)
    total_loss = tl.full((block_size,), 0.0, tl.float64)

    for frame in range(first, last):
        row = samples + 6 * frame
        desired = gain * tl.load(row + 3)
        dt = tl.load(row + 4)
        steps = tl.load(row + 5).to(tl.int32)
        ratio = dt / tl.where(time_constant > 0.0, time_constant, 1.0)
        # 用 expm1 的泰勒展开避免小步长下 1 - exp(-ratio) 的消减误差。
        alpha = tl.where(ratio < 1e-4, ratio * (1.0 - ratio * (0.5 - ratio / 6.0)), 1.0 - tl.exp(-ratio))
        previous_fraction = tl.where(time_constant > 0.0, alpha / ratio, 0.0)
        alpha = tl.where(time_constant > 0.0, alpha, 1.0)

        # 单个铰链的约束空间逆惯量为 1 / J，frictionloss 约束的位置误差为零。
        # 按 MuJoCo solref/solimp 求解带限幅的标量约束力，再隐式积分黏性阻尼。
        friction_rate = 2.0 / (impedance_width * tl.maximum(friction_time, 2.0 * dt))
        velocity_step = dt / (inertia + dt * damping)
        for _ in range(steps):
            back_emf = torque_speed_slope * velocity
            lower = tl.maximum(-effort_limit, tl.minimum(effort_limit, -stall_torque - back_emf))
            upper = tl.maximum(-effort_limit, tl.minimum(effort_limit, stall_torque - back_emf))
            torque_target = tl.minimum(upper, tl.maximum(lower, desired))
            torque_difference = torque_target - torque
            average_torque = torque_target - previous_fraction * torque_difference
            torque += alpha * torque_difference

            passive_adjusted = average_torque - damping * velocity
            constraint_force = -impedance * (inertia * friction_rate * velocity + passive_adjusted)
            friction_force = tl.minimum(friction, tl.maximum(-friction, constraint_force))
            velocity += velocity_step * (passive_adjusted + friction_force)
            position += dt * velocity

        valid = valid & (tl.abs(position) < float("inf")) & (tl.abs(velocity) <= 1e5)
        if position_weight != 0.0:
            error_q = position - tl.load(row + 6)
            total_loss += position_weight * error_q * error_q
        if velocity_weight != 0.0:
            error_v = velocity - tl.load(row + 7)
            total_loss += velocity_weight * error_v * error_v
        if torque_weight != 0.0:
            error_tau = torque - tl.load(row + 8)
            total_loss += torque_weight * error_tau * error_tau

    score = tl.where(valid, total_loss / (last - first), float("inf"))
    tl.store(losses + trial * count + lane, score, lane < count)


class BatchedMotorObjective:
    def __init__(self, simulator, datasets, weights, scales, device):
        self.device = torch.device(device)
        motor = simulator.motor
        model = simulator.model
        self.default_gain = motor["torque_scale"]
        self.kernel_options = dict(
            effort_limit=motor["effort_limit"], stall_torque=motor["stall_torque_nm"],
            torque_speed_slope=motor["stall_torque_nm"] / simulator.no_load_speed,
            friction_time=float(model.dof_solref[0, 0]), impedance=float(model.dof_solimp[0, 0]),
            impedance_width=float(model.dof_solimp[0, 1]),
            position_weight=weights["position"] / scales["position"] ** 2,
            velocity_weight=weights["velocity"] / scales["velocity"] ** 2,
            torque_weight=weights["torque"] / scales["torque"] ** 2,
        )
        rows, initial = [], []
        for dataset in datasets:
            q, velocity = dataset["position"], dataset["velocity"]
            tau = dataset["feedback_torque"]
            if tau is None:
                tau = np.zeros_like(q)
            rows.append(np.column_stack((
                q, velocity, tau, dataset["ref_torque"], np.r_[dataset["substep_dt"], 0.0], np.r_[dataset["substeps"], 0],
            )))
            initial.append((dataset["load_inertia"], dataset["initial_torque"]))
        self.samples = torch.as_tensor(np.concatenate(rows), dtype=torch.float64, device=self.device)
        self.offsets = torch.as_tensor(np.r_[0, np.cumsum([len(row) for row in rows])], dtype=torch.int64, device=self.device)
        self.initial = torch.as_tensor(initial, dtype=torch.float64, device=self.device)
        self.n_trials = len(rows)

    def __call__(self, params):
        # 每代上传候选参数，日志和时间步保持在设备上。
        if params.shape[1] == 4:
            params = np.column_stack((params, np.full(len(params), self.default_gain)))
        device_params = torch.as_tensor(np.ascontiguousarray(params.T), dtype=torch.float64, device=self.device)
        count = len(params)
        losses = torch.empty((self.n_trials, count), dtype=torch.float64, device=self.device)
        device_context = torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext()
        with device_context:
            _population_loss[(triton.cdiv(count, 32), self.n_trials)](
                device_params, self.samples, self.offsets, self.initial, losses,
                count=count, block_size=32, num_warps=1, **self.kernel_options,
            )
        return losses.mean(dim=0).cpu().numpy()
