"""辨识两个悬空轮的黏性阻尼、库仑摩擦和轴向转动惯量。

直接加载 wheels.xml，两个轮轴由固定支架支撑，只有轮子可以转动。
输入参考轮速 ref_dq [rad/s]，以仿真轮速反馈驱动，联合拟合左右轮的 damping、frictionloss 和 armature。
各轮的等效轴向惯量是轮体绕轮轴的惯量与关节附加转动惯量 armature 之和。

每次实验的轮轴姿态由 XML 固定，初始速度为零。
轮角取 CSV 首帧的关节角度 [rad]，拟合使用左右轮角速度 [rad/s]。
缺少某轮的角速度列时，用该轮的连续角度求导。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import mujoco
from mujoco import sysid
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))
from tools.sysid.filtering import align_sample_grid, lowpass
from tools.sysid.fit_curves import save_fit_curves

WHEEL_JOINTS = {side: f"{side}_wheel_joint" for side in ("left", "right")}
WHEEL_ACTUATORS = {side: f"{joint}_ctrl" for side, joint in WHEEL_JOINTS.items()}
JOINT_PARAMETER_FIELDS = {"damping": "damping", "friction": "frictionloss", "armature": "armature"}
OBSERVATIONS = [
    (f"{joint}_qvel", sysid.SignalType.MjStateQVel)
    for joint in WHEEL_JOINTS.values()
]


@dataclass(frozen=True)
class SysIDConfig:
    model: Path
    data: tuple[Path, ...]
    out: Path

    # 速度反馈增益，与采集时实机使用的增益一致 [N·m·s/rad]。
    wheel_kd: float = 0.3

    # 供使用力矩输入的串口实时验证读取。
    left_torque_sign: float = 1.0
    right_torque_sign: float = 1.0

    damping_left0: float = 0.001  # 单位为 Nms/rad；初值取大于零下界的数值。
    damping_right0: float = 0.001
    damping_max: float = 0.5
    friction_left0: float = 0.023  # 单位为 Nm，初值来自 MJCF 中的轮关节。
    friction_right0: float = 0.023
    friction_max: float = 1.0

    # 对实测速度做离线滤波；None 关闭。参考轮速保留原值。
    sample_rate_hz: float = 1000.0
    filter_cutoff_hz: float | None = 50.0
    timestamp_grid_tolerance_s: float | None = None

    max_iters: int = 30
    threads: int = 0
    armature_left0: float = 0.001  # 单位为 kg·m²，初值来自双轮 MJCF。
    armature_right0: float = 0.001
    armature_max: float = 0.1


# 在此填写包含参考轮速和实测运动数据的轨迹路径。
CFG = SysIDConfig(
    model=PROJECT_ROOT / "assets/robot/ngxy_infantry_v1/mjcf/wheels.xml",
    data=(
        PROJECT_ROOT / "logs/sysid/wheels_20261210_203439.csv",
        PROJECT_ROOT / "logs/sysid/wheels_20261210_203911.csv",
    ),
    out=PROJECT_ROOT / "tools/sysid/results/wheels",
    sample_rate_hz=500.0,
    timestamp_grid_tolerance_s=0.001,  # 串口日志的 MCU 时间戳以毫秒记录。
)


def load_wheel_spec(cfg: SysIDConfig, *, torque_control: bool = False) -> mujoco.MjSpec:
    """加载双轮专用模型，配置使用参考轮速的反馈执行器。"""
    spec = mujoco.MjSpec.from_file(str(cfg.model.resolve()))
    # 确保导出的模型在结果目录中也能找到网格资源。
    spec.meshdir = str((cfg.model.resolve().parent / spec.meshdir).resolve())
    for name in WHEEL_ACTUATORS.values():
        actuator = spec.actuator(name)
        if actuator is None:
            raise ValueError(f"模型中找不到轮轴执行器 {name}")
        if torque_control:
            actuator.set_to_motor()
        else:
            # 将关节速度反馈增益换算到执行器坐标，轮轴输出力矩仍按 wheel_kd 计算。
            gear_squared = float(actuator.gear[0]) ** 2
            if not gear_squared > 0:
                raise ValueError(f"{name}: 速度控制需要非零的关节传动比")
            actuator.set_to_velocity(kv=cfg.wheel_kd / gear_squared)
    return spec


def load_log(path: Path, model: mujoco.MjModel, cfg: SysIDConfig):
    """读取参考轮速和实测速度，并用首帧角度构造初始状态。"""
    raw = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True, dtype=float, encoding="utf-8-sig"))
    columns = raw.dtype.names or ()
    input_columns = ("time", "ref_dq_left", "ref_dq_right")
    required = (*input_columns, *(f"q_{side}" for side in WHEEL_JOINTS))
    missing = [name for name in required if name not in columns]
    if missing:
        raise ValueError(f"{path}: missing columns: {missing}")
    if len(raw) < 10:
        raise ValueError(f"{path}: trajectory needs at least 10 rows")
    speed_sources = {
        side: f"dq_{side}" if f"dq_{side}" in columns else f"q_{side}"
        for side in WHEEL_JOINTS
    }
    used = (*input_columns, *speed_sources.values())
    if any(not np.all(np.isfinite(raw[name])) for name in used):
        raise ValueError(f"{path}: input columns contain NaN or infinity")
    t = raw["time"] - raw["time"][0]
    if np.any(np.diff(t) <= 0):
        raise ValueError(f"{path}: time must be strictly increasing")
    if cfg.filter_cutoff_hz is not None and cfg.timestamp_grid_tolerance_s is not None:
        t = align_sample_grid(t, cfg.sample_rate_hz, path, tolerance_s=cfg.timestamp_grid_tolerance_s)

    q0 = model.qpos0.copy()
    speeds = []
    for side, joint in WHEEL_JOINTS.items():
        angle_column = f"q_{side}"
        initial_angle = raw[angle_column][0]
        if not np.isfinite(initial_angle):
            raise ValueError(f"{path}: first {angle_column} must be finite")
        q0[model.joint(joint).qposadr[0]] = initial_angle

        source = speed_sources[side]
        values = lowpass(t, raw[source], cfg.sample_rate_hz, cfg.filter_cutoff_hz)
        speeds.append(np.gradient(values, t) if source == angle_column else values)

    ctrl = np.zeros((len(t), model.nu))
    for side, name in WHEEL_ACTUATORS.items():
        motor = model.actuator(name).id
        ctrl[:, motor] = raw[f"ref_dq_{side}"] * model.actuator_gear[motor, 0]
    control = sysid.TimeSeries.from_control_names(t, ctrl, model)
    measured = sysid.TimeSeries.from_names(t, np.column_stack(speeds), model, names=OBSERVATIONS)

    # 与实机流程一致：两个轮子开始驱动前就开始记录，初始速度为零。
    state = sysid.create_initial_state(model, q0, np.zeros(model.nv))
    return control, measured, state


def set_joint_parameter(joint_name: str, attr: str):
    def modifier(spec: mujoco.MjSpec, parameter: sysid.Parameter):
        joint = spec.joint(joint_name)
        value = float(parameter.value[0])
        if attr == "damping" and isinstance(joint.damping, np.ndarray):
            joint.damping[0] = value  # MuJoCo 3.10 中的线性阻尼系数。
        else:
            setattr(joint, attr, value)
    return modifier


def build_params(cfg: SysIDConfig, *, include_armature: bool = True) -> sysid.ParameterDict:
    params = sysid.ParameterDict()
    for quantity, attr in JOINT_PARAMETER_FIELDS.items():
        if quantity == "armature" and not include_armature:
            continue
        for side, joint in WHEEL_JOINTS.items():
            name = f"{quantity}_{side}"
            params.add(sysid.Parameter(
                name,
                nominal=getattr(cfg, f"{name}0"),
                min_value=0.0,
                max_value=getattr(cfg, f"{quantity}_max"),
                modifier=set_joint_parameter(joint, attr),
            ))
    return params


def validate_config(cfg: SysIDConfig) -> None:
    if not cfg.data:
        raise ValueError("CFG.data is empty; add measured wheel CSV paths")
    for path in (cfg.model, *cfg.data):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not np.isfinite(cfg.wheel_kd) or cfg.wheel_kd <= 0:
        raise ValueError("wheel_kd 必须为有限正数")
    if cfg.max_iters <= 0:
        raise ValueError("max_iters must be positive")
    for quantity in JOINT_PARAMETER_FIELDS:
        upper = getattr(cfg, f"{quantity}_max")
        if not np.isfinite(upper) or upper <= 0:
            raise ValueError(f"{quantity}_max must be finite and positive")
        for side in WHEEL_JOINTS:
            if not 0 <= getattr(cfg, f"{quantity}_{side}0") <= upper:
                raise ValueError(f"{quantity}_{side}0 must be inside [0, {upper}]")


def main(cfg: SysIDConfig = CFG) -> None:
    validate_config(cfg)
    spec = load_wheel_spec(cfg)
    model = spec.compile()
    if (model.nq, model.nv, model.nu) != (2, 2, 2):
        raise ValueError("The fixed-leg model must have exactly two wheel joints and actuators")
    print(f"[model] 固定轮轴模型：{cfg.model}，nq={model.nq}, nv={model.nv}, nu={model.nu}")
    print(f"[model] 速度反馈，输入为 ref_dq [rad/s]，Kd={cfg.wheel_kd:g}")
    print("[initial] 轮轴姿态由 XML 固定，轮角取 CSV 首帧，qvel=0")

    controls, measurements, initial_states = [], [], []
    for path in cfg.data:
        control, measured, state = load_log(path, model, cfg)
        controls.append(control)
        measurements.append(measured)
        initial_states.append(state)
        print(f"[data] {path}: {len(control.times)} samples")

    sequences = sysid.ModelSequences(
        name="suspended_wheels",
        spec=spec,
        sequence_name=[path.stem for path in cfg.data],
        initial_state=initial_states,
        control=controls,
        sensordata=measurements,
        allow_missing_sensors=True,
    )
    residual_kwargs = dict(
        models_sequences=[sequences], enabled_observations=OBSERVATIONS, resample_true=True,
    )
    if cfg.threads > 0:
        residual_kwargs["n_threads"] = cfg.threads
    residual_fn = sysid.build_residual_fn(**residual_kwargs)
    params = build_params(cfg)
    print("[sysid] 用左右轮角速度辨识 damping、friction 和 armature")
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

    cfg.out.mkdir(parents=True, exist_ok=True)
    sysid.save_results(cfg.out, [sequences], params, opt_params, opt_result, residual_fn)
    identified_spec = sysid.apply_param_modifiers_spec(opt_params, spec)
    identified_spec.to_file(str(cfg.out / "identified_wheels.xml"))
    np.savez(cfg.out / "identified_params.npz", **{
        name: np.asarray(parameter.value).copy()
        for name, parameter in opt_params.parameters.items()
    })
    for name, parameter in opt_params.parameters.items():
        print(f"  {name:20s} = {float(parameter.value[0]):.9g}")
    for side, joint in WHEEL_JOINTS.items():
        dof = model.joint(joint).dofadr[0]
        wheel_inertia = model.dof_M0[dof] - model.dof_armature[dof]
        equivalent_inertia = wheel_inertia + opt_params[f"armature_{side}"].value.item()
        print(f"  {side} 等效轴向惯量 = {equivalent_inertia:.9g} kg·m²")
    save_fit_curves(cfg.out, sequences, residual_fn, params, opt_params)
    print(f"[done] {cfg.out}")


if __name__ == "__main__":
    main()
