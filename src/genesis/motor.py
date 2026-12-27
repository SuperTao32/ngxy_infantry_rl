"""批量模拟参考力矩纯延迟、电机限幅和一阶响应。"""

import math

import torch

from .utils.tensor_utils import as_gain_tensor


ACTUATOR_DELAY_KEYS = ("joint_actuator_delay_s", "wheel_actuator_delay_s")


def add_actuator_delay_arguments(parser):
    for key in ACTUATOR_DELAY_KEYS:
        parser.add_argument(
            "--" + key.replace("_", "-"), type=float, metavar="SECONDS",
            help="tau_ref-to-tau_fdb pure delay for this motor group in seconds (0 disables the delay)",
        )


def apply_actuator_delay_arguments(parser, env_cfg, args):
    for key in ACTUATOR_DELAY_KEYS:
        value = getattr(args, key)
        if value is not None:
            if not math.isfinite(value) or value < 0.0:
                parser.error(f"{key} must be finite and nonnegative")
            env_cfg[key] = value


class FirstOrderDCMotor:
    """力矩和转速参数均以关节输出轴为基准。"""

    def __init__(self, torque, *, dt, time_constant_s, delay_s=0.0, dc_motor=None, max_delay_s=None):
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("motor dt must be finite and positive")
        if not math.isfinite(time_constant_s) or time_constant_s < 0.0:
            raise ValueError("motor time constant must be finite and nonnegative")
        if not math.isfinite(delay_s) or delay_s < 0.0:
            raise ValueError("actuator delay must be finite and nonnegative")
        if max_delay_s is not None and (not math.isfinite(max_delay_s) or max_delay_s < delay_s):
            raise ValueError("maximum actuator delay must be finite and at least the nominal delay")
        self.torque = torque
        self.dt = dt
        self.time_constant_s = time_constant_s
        self.delay_s = delay_s
        # 在一个物理步内保持目标力矩时的一阶系统精确解。
        self.response_weight = -math.expm1(-dt / time_constant_s) if time_constant_s else 1.0
        # 在第一个达到纯延迟时长的底层拍读取该参考力矩。
        self.delay_steps = self._delay_steps(delay_s)
        self._env_delay_steps = None
        self._env_response_weight = None
        history_steps = self.delay_steps
        if max_delay_s is not None:
            history_steps = self._delay_steps(max_delay_s)
            self._env_ids = torch.arange(len(torque), device=torque.device)
            self._env_delay_steps = torch.full_like(self._env_ids, self.delay_steps)
            self._env_response_weight = torch.full_like(torque, self.response_weight)
        self._ref_history = torque.new_zeros((history_steps + 1, *torque.shape)) if history_steps else None
        self._cursor = 0
        self.stall_torque = None
        if dc_motor is not None:
            self._configure_dc_motor(**dc_motor)

    def _delay_steps(self, delay_s):
        ticks = delay_s / self.dt
        nearest = round(ticks)
        steps = nearest if math.isclose(ticks, nearest, rel_tol=0.0, abs_tol=1e-12) else math.ceil(ticks)
        return max(1, steps) if delay_s else 0

    def set_response(self, env_ids, *, delay_s, time_constant_s):
        """组内共享延迟拍数，时间常数支持逐电机或逐环境给定。"""
        ticks = delay_s / self.dt
        nearest = ticks.round()
        steps = torch.where((ticks - nearest).abs() <= 1e-12, nearest, ticks.ceil())
        self._env_delay_steps[env_ids] = steps.clamp_min_(1).masked_fill_(delay_s == 0.0, 0).long()
        if time_constant_s.ndim == 1:
            time_constant_s = time_constant_s[:, None]
        # T=0 对应瞬时响应，浮点除法得到 -inf，权重恰为 1。
        weight = -torch.expm1(-self.dt / time_constant_s)
        self._env_response_weight[env_ids] = weight.to(self.torque.dtype)

    def _configure_dc_motor(self, *, stall_torque_nm, no_load_speed_rpm=None, no_load_speed_rad_s=None, torque_scale=1.0):
        if (no_load_speed_rpm is None) == (no_load_speed_rad_s is None):
            raise ValueError("set exactly one of no_load_speed_rpm and no_load_speed_rad_s")

        def positive_parameter(value, name):
            count = self.torque.shape[-1]
            parameter = as_gain_tensor(value, count, device=self.torque.device, dtype=self.torque.dtype)
            if parameter.shape != (count,) or not (parameter.isfinite() & (parameter > 0.0)).all():
                raise ValueError(f"{name} must be a positive finite scalar or contain {count} positive finite values")
            return parameter

        self.stall_torque = positive_parameter(stall_torque_nm, "stall_torque_nm")
        if no_load_speed_rpm is not None:
            self.no_load_speed_rad_s = positive_parameter(no_load_speed_rpm, "no_load_speed_rpm") * (math.tau / 60.0)
        else:
            # 已保存的训练配置可能仍使用 rad/s。
            self.no_load_speed_rad_s = positive_parameter(no_load_speed_rad_s, "no_load_speed_rad_s")
        self.torque_scale = positive_parameter(torque_scale, "torque_scale")

    def compute(self, tau_ref, velocity, effort_limit, *, strength=1.0):
        """推进一拍，按当前速度限幅已到达电机的参考力矩。"""
        demand = tau_ref
        if self._ref_history is not None:
            cursor = self._cursor
            self._ref_history[cursor].copy_(tau_ref)
            if self._env_delay_steps is None:
                demand = self._ref_history[(cursor - self.delay_steps) % len(self._ref_history)]
            else:
                slots = (cursor - self._env_delay_steps) % len(self._ref_history)
                demand = self._ref_history[slots, self._env_ids]
            self._cursor = (cursor + 1) % len(self._ref_history)

        effort_min = -effort_limit
        if self.stall_torque is not None:
            demand = demand * self.torque_scale
            stall_torque = self.stall_torque * strength
            back_emf_torque = stall_torque * (velocity / self.no_load_speed_rad_s)
            lower = (-stall_torque - back_emf_torque).clamp_(effort_min, effort_limit)
            upper = (stall_torque - back_emf_torque).clamp_(effort_min, effort_limit)
            demand.clamp_(lower, upper)
        else:
            # 兼容未保存直流电机参数的旧实验。
            demand = demand.clamp(effort_min, effort_limit)

        if self._env_response_weight is not None:
            return self.torque.lerp_(demand, self._env_response_weight)
        if self.response_weight == 1.0:
            return self.torque.copy_(demand)
        return self.torque.lerp_(demand, self.response_weight)

    def reset(self, env_ids):
        self.torque[env_ids] = 0.0
        if self._ref_history is not None:
            self._ref_history[:, env_ids] = 0.0
