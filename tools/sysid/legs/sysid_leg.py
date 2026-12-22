#!/usr/bin/env python3
"""
左右腿闭链机构的 MuJoCo 系统辨识脚本。

默认辨识四个主动关节等效参数：
    damping_front, damping_rear      黏性阻尼 [Nms/rad]
    friction_front, friction_rear    库仑摩擦 [Nm]
也可单独辨识气弹簧，此时腿部关节参数沿用 MJCF。

测量输入：
    主动关节参考角度 ref_q [rad]。MuJoCo 以仿真关节状态闭环计算 PD 力矩。

测量输出：
    主动关节位置 q 和速度 dq。

说明：
- 从动关节的阻尼和摩擦参数保持 MJCF 中的定义。
- 保留模型中的闭链等式约束。
- 每次加载所选侧的单腿模型，默认模型的基座固定在 z=1 m。
- 气弹簧由 MuJoCo 按滑动关节状态计算；CSV 无需记录气弹簧力。
- 每条轨迹用 CSV 首帧的实测主动关节角度求解闭链初态，所有初始速度为零。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
import sys

import numpy as np

import mujoco
from mujoco import sysid

# ---------------------------------------------------------------------------
# 用户配置
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))
from tools.sysid.filtering import align_sample_grid, lowpass
from tools.sysid.fit_curves import save_fit_curves
from tools.sysid.gas_spring import GAS_SPRING_FIT_NOMINALS, build_model_with_gas_springs, gas_spring_modifier
from tools.sysid.models import joint_modifier, load_suspended_spec, make_leg_initial_state
from tools.sysid.targets import MODEL_DIR, RESULTS_DIR, active_joints, drive_actuators, reference_columns


DEFAULT_GAS_SPRING_FIT = ("preload_force", "stiffness", "quadratic_stiffness", "damping")


@dataclass(frozen=True)
class SysIDConfig:
    # 输入与输出路径。将所有轨迹加入 data，进行联合拟合。
    model: Path
    data: tuple[Path, ...]
    out: Path
    leg: str

    # 位置 PD 增益，与采集时实机使用的增益一致。
    joint_kp: float = 50.0  # N·m/rad
    joint_kd: float = 2.0  # N·m·s/rad

    # 供使用力矩输入的串口实时验证读取。
    front_torque_sign: float = 1.0
    rear_torque_sign: float = 1.0

    # 主动关节黏性阻尼：初始猜测值与上界 [Nms/rad]。
    damping_front0: float = 0.0
    damping_rear0: float = 0.0323859608
    damping_max: float = 3.0

    # 主动关节库仑摩擦：初始猜测值与上界 [Nm]。
    # front 的初值 1.5 来自 MJCF；rear 的初值取大于零下界的数值。
    friction_front0: float = 0.972925253
    friction_rear0: float = 0.832181162
    friction_max: float = 6.0

    # 对实测速度做离线滤波；None 关闭。参考角度保留原值。
    sample_rate_hz: float = 500.0
    filter_cutoff_hz: float | None = 50.0

    max_iters: int = 100
    threads: int = 0  # <= 0 时由 SysID 库选择线程数。

    # 非空时只拟合选中的气弹簧参数，名称见 GAS_SPRING_FIT_NOMINALS。
    fit_gas_spring: tuple[str, ...] = ()

    @property
    def active_joints(self) -> dict[str, str]:
        return active_joints(f"{self.leg}_leg")

    @property
    def active_actuators(self) -> dict[str, str]:
        return drive_actuators(f"{self.leg}_leg")

    @property
    def spring_joint(self) -> str:
        return f"{self.leg}_spring2_joint"

    @property
    def observations(self) -> list[tuple[str, sysid.SignalType]]:
        return [
            (f"{joint}_{state}", signal_type)
            for state, signal_type in (("qpos", sysid.SignalType.MjStateQPos), ("qvel", sysid.SignalType.MjStateQVel))
            for joint in self.active_joints.values()
        ]


CONFIGS = {
    leg: SysIDConfig(
        leg=leg,
        model=MODEL_DIR / f"{leg}_leg.xml",
        data=(),
        out=RESULTS_DIR / f"{leg}_leg_gas_spring",
    )
    for leg in ("left", "right")
}

# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


def actuator_id(model: mujoco.MjModel, name: str) -> int:
    idx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    if idx < 0:
        raise KeyError(f"Actuator not found: {name}")
    return idx


def make_initial_state(model: mujoco.MjModel, cfg: SysIDConfig, measured_angles) -> np.ndarray:
    return make_leg_initial_state(model, f"{cfg.leg}_leg", measured_angles)


def load_log(
    path: Path,
    model: mujoco.MjModel,
    cfg: SysIDConfig,
):
    """读取参考位置和实测 q/dq。缺少 dq 时，对滤波后的实测角度求导。"""
    raw = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True, dtype=float, encoding="utf-8-sig"))
    columns = raw.dtype.names or ()
    required = ("time", *reference_columns(f"{cfg.leg}_leg"), "q_front", "q_rear")
    missing = [name for name in required if name not in columns]
    if missing:
        raise ValueError(f"{path}: missing required columns: {missing}")

    t = np.asarray(raw["time"], dtype=float)
    if len(t) < 10:
        raise ValueError(f"{path}: trajectory is too short ({len(t)} rows).")
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError(f"{path}: time must be finite and strictly increasing.")
    t = t - t[0]
    if cfg.filter_cutoff_hz is not None:
        t = align_sample_grid(t, cfg.sample_rate_hz, path)

    if any(not np.isfinite(raw[name]).all() for name in required[1:]):
        raise ValueError(f"{path}: reference and measured joint positions must be finite.")

    ctrl = np.zeros((len(t), model.nu), dtype=float)
    angles, speeds = [], []
    for channel, name in cfg.active_actuators.items():
        motor = actuator_id(model, name)
        ctrl[:, motor] = raw[f"ref_q_{channel}"] * model.actuator_gear[motor, 0]
        angle = raw[f"q_{channel}"]
        angles.append(angle)
        dq_column = f"dq_{channel}"
        if dq_column in columns:
            speeds.append(lowpass(t, raw[dq_column], cfg.sample_rate_hz, cfg.filter_cutoff_hz))
        else:
            speeds.append(np.gradient(lowpass(t, angle, cfg.sample_rate_hz, cfg.filter_cutoff_hz), t))

    control_ts = sysid.TimeSeries.from_control_names(t, ctrl, model)
    measurement_ts = sysid.TimeSeries.from_names(t, np.column_stack(angles + speeds), model, names=cfg.observations)

    return control_ts, measurement_ts


def load_sequence(path: Path, model: mujoco.MjModel, cfg: SysIDConfig):
    control, measured = load_log(path, model, cfg)
    # load_log 将未经滤波的主动关节角度放在观测的前两列。
    try:
        initial = make_initial_state(model, cfg, measured.data[0, :2])
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return control, measured, initial


# ---------------------------------------------------------------------------
# 系统辨识参数
# ---------------------------------------------------------------------------


def load_spec(cfg: SysIDConfig, *, torque_control: bool = False) -> mujoco.MjSpec:
    target = f"{cfg.leg}_leg"
    if torque_control:
        return load_suspended_spec(target, cfg.model)
    return load_suspended_spec(target, cfg.model, kp=cfg.joint_kp, kd=cfg.joint_kd)


def build_params(cfg: SysIDConfig) -> sysid.ParameterDict:
    params = sysid.ParameterDict()
    if cfg.fit_gas_spring:
        unknown = set(cfg.fit_gas_spring).difference(GAS_SPRING_FIT_NOMINALS)
        if unknown:
            raise ValueError(f"未知的气弹簧辨识参数 {sorted(unknown)}")
        for name, nominal in GAS_SPRING_FIT_NOMINALS.items():
            if name in cfg.fit_gas_spring:
                params.add(
                    sysid.Parameter(
                        f"gas_spring_{name}",
                        nominal=nominal,
                        min_value=0.0,
                        max_value=np.inf,
                        modifier=gas_spring_modifier(cfg.spring_joint, name),
                    )
                )
        return params

    for parameter, field in (("damping", "damping"), ("friction", "frictionloss")):
        for channel, joint in cfg.active_joints.items():
            name = f"{parameter}_{channel}"
            params.add(
                sysid.Parameter(
                    name,
                    nominal=getattr(cfg, f"{name}0"),
                    min_value=0.0,
                    max_value=getattr(cfg, f"{parameter}_max"),
                    modifier=joint_modifier(joint, field),
                )
            )

    return params


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def validate_config(cfg: SysIDConfig) -> None:
    if cfg.leg not in CONFIGS:
        raise ValueError("leg must be left or right")
    if not cfg.data:
        raise ValueError("请通过 --data 指定至少一份 CSV 轨迹")
    if not cfg.model.is_file():
        raise FileNotFoundError(f"CFG.model does not exist: {cfg.model}")
    missing_data = [path for path in cfg.data if not path.is_file()]
    if missing_data:
        raise FileNotFoundError(f"CFG.data contains missing files: {missing_data}")
    if cfg.max_iters <= 0:
        raise ValueError("CFG.max_iters must be positive")
    if not np.isfinite(cfg.joint_kp) or cfg.joint_kp <= 0:
        raise ValueError("joint_kp 必须为有限正数")
    if not np.isfinite(cfg.joint_kd) or cfg.joint_kd < 0:
        raise ValueError("joint_kd 必须为有限非负数")
    if not 0 <= cfg.damping_front0 <= cfg.damping_max or not 0 <= cfg.damping_rear0 <= cfg.damping_max:
        raise ValueError("CFG damping initial guesses must be inside [0, damping_max]")
    if not 0 <= cfg.friction_front0 <= cfg.friction_max or not 0 <= cfg.friction_rear0 <= cfg.friction_max:
        raise ValueError("CFG friction initial guesses must be inside [0, friction_max]")


def main(cfg: SysIDConfig):
    validate_config(cfg)

    # 输入 MJCF 已经是固定基座、悬空的单腿模型。
    print(f"[model] SysID MJCF: {cfg.model}")
    spec = load_spec(cfg)
    has_spring = spec.joint(cfg.spring_joint) is not None
    if cfg.fit_gas_spring and not has_spring:
        raise ValueError(f"请用 --model 指定含气弹簧关节 {cfg.spring_joint} 的单腿 MJCF")
    model = spec.compile()

    print(f"[model] nq={model.nq}, nv={model.nv}, nu={model.nu}, " f"neq={model.neq}, nsensordata={model.nsensordata}")
    if has_spring:
        print(f"[model] gas spring law on {cfg.spring_joint}")
    print(f"[model] 位置 PD，输入为 ref_q [rad]，Kp={cfg.joint_kp:g}，Kd={cfg.joint_kd:g}")

    print("[initial] 每条轨迹用 CSV 首帧实测角度求解闭链初态，qvel=0")

    controls = []
    measurements = []
    initial_states = []
    sequence_names = []

    for path in cfg.data:
        control_ts, measurement_ts, initial_state = load_sequence(path, model, cfg)
        controls.append(control_ts)
        measurements.append(measurement_ts)
        initial_states.append(initial_state)
        sequence_names.append(path.stem)
        print(f"[data] loaded {path}: {len(control_ts.times)} samples")

    ms = sysid.ModelSequences(
        name=f"{cfg.leg}_leg_closed_chain",
        spec=spec,
        sequence_name=sequence_names,
        initial_state=initial_states,
        control=controls,
        sensordata=measurements,
        allow_missing_sensors=True,
    )

    params = build_params(cfg)

    # 选择 q 和 dq 作为观测量；默认残差会按测量信号幅值归一化，
    # 因此通常可以先使用相同权重。
    n_threads = None if cfg.threads <= 0 else cfg.threads
    residual_kwargs = dict(
        models_sequences=[ms],
        build_model=build_model_with_gas_springs,
        enabled_observations=cfg.observations,
        resample_true=True,
    )
    if n_threads is not None:
        residual_kwargs["n_threads"] = n_threads

    residual_fn = sysid.build_residual_fn(**residual_kwargs)

    print(f"\n[sysid] optimizing {params.size} parameters:")
    for name, p in params.parameters.items():
        print(f"  {name:18s} x0={float(p.value[0]):.6g} " f"[{float(p.min_value[0]):.6g}, {float(p.max_value[0]):.6g}]")

    opt_params, opt_result = sysid.optimize(
        initial_params=params,
        residual_fn=residual_fn,
        optimizer="scipy_parallel_fd",
        loss="soft_l1",
        x_scale="jac",
        max_iters=cfg.max_iters,
        check_conditioning=True,
        verbose=True,
    )

    print("\n[result]")
    for name, p in opt_params.parameters.items():
        print(f"  {name:18s} = {float(p.value[0]):.9g}")

    cfg.out.mkdir(parents=True, exist_ok=True)
    sysid.save_results(
        cfg.out,
        [ms],
        params,
        opt_params,
        opt_result,
        residual_fn,
    )

    np.savez(
        cfg.out / "identified_params.npz",
        **{name: np.asarray(p.value).copy() for name, p in opt_params.parameters.items()},
    )
    save_fit_curves(cfg.out, ms, residual_fn, params, opt_params)
    print(f"\n[done] results saved to: {cfg.out}")


def cli(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        from tools.sysid.pace import run_from_yaml

        run_from_yaml(Path(__file__).with_name("config.yaml"), ("left_leg", "right_leg"))
        return

    parser = argparse.ArgumentParser(description="无参数时按 config.yaml 拟合。以下为兼容旧数据和气弹簧辨识的选项。")
    parser.add_argument("--leg", choices=CONFIGS, default="left", help="辨识侧，默认 left")
    parser.add_argument("--data", nargs="+", type=Path, required=True, help="用于联合拟合的 CSV 文件")
    parser.add_argument("--model", type=Path, help="所选腿的单腿 MJCF")
    parser.add_argument("--out", type=Path, help="输出目录")
    parser.add_argument("--joint-kp", type=float, help="实车位置反馈增益，默认 50 N·m/rad")
    parser.add_argument("--joint-kd", type=float, help="实车速度反馈增益，默认 2 N·m·s/rad")
    parser.add_argument("--sample-rate-hz", type=float, help="CSV 采样频率，默认 500 Hz")
    parser.add_argument(
        "--fit-gas-spring", nargs="*", choices=tuple(GAS_SPRING_FIT_NOMINALS),
        help="固定腿部关节参数，只拟合气弹簧。省略参数名时固定零位压缩量，拟合预载力、线性刚度、二次刚度和阻尼",
    )
    args = parser.parse_args(argv)
    optional = ("model", "out", "sample_rate_hz", "joint_kp", "joint_kd")
    overrides = {name: getattr(args, name) for name in optional if getattr(args, name) is not None}
    overrides["data"] = tuple(args.data)
    if args.fit_gas_spring is not None:
        overrides["fit_gas_spring"] = tuple(args.fit_gas_spring) or DEFAULT_GAS_SPRING_FIT
    try:
        cfg = replace(CONFIGS[args.leg], **overrides)
        if cfg.fit_gas_spring and args.out is None:
            cfg = replace(cfg, out=cfg.out / "gas_spring")
        main(cfg)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"SysID: {exc}\n")


if __name__ == "__main__":
    cli()
