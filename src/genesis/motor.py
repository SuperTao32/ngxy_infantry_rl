"""批量模拟参考力矩纯延迟、电机限幅和一阶响应。"""

import math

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

    def __init__(self, torque, *, dt, time_constant_s, delay_s=0.0, dc_motor=None):
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("motor dt must be finite and positive")
        if not math.isfinite(time_constant_s) or time_constant_s < 0.0:
            raise ValueError("motor time constant must be finite and nonnegative")
        if not math.isfinite(delay_s) or delay_s < 0.0:
            raise ValueError("actuator delay must be finite and nonnegative")
        self.torque = torque
        # 在一个物理步内保持目标力矩时的一阶系统精确解。
        self.response_weight = -math.expm1(-dt / time_constant_s) if time_constant_s else 1.0
        # 在第一个达到纯延迟时长的底层拍读取该参考力矩。
        ticks = delay_s / dt
        nearest = round(ticks)
        delay_steps = nearest if math.isclose(ticks, nearest, rel_tol=0.0, abs_tol=1e-12) else math.ceil(ticks)
        self.delay_steps = max(1, delay_steps) if delay_s else 0
        self._ref_history = torque.new_zeros((self.delay_steps + 1, *torque.shape)) if self.delay_steps else None
        self._cursor = 0
        self.stall_torque = None
        if dc_motor is not None:
            self._configure_dc_motor(**dc_motor)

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
            demand = self._ref_history[(cursor - self.delay_steps) % len(self._ref_history)]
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

        if self.response_weight == 1.0:
            return self.torque.copy_(demand)
        return self.torque.lerp_(demand, self.response_weight)

    def reset(self, env_ids):
        self.torque[env_ids] = 0.0
        if self._ref_history is not None:
            self._ref_history[:, env_ids] = 0.0
