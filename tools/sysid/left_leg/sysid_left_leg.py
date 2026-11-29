#!/usr/bin/env python3
"""联合辨识左腿的关节动力学、闭链 anchor 和主动关节零点。"""

from __future__ import annotations

import csv
from dataclasses import dataclass, replace
from functools import partial
import json
from pathlib import Path
import sys

import mujoco
from mujoco import rollout, sysid
import numpy as np
from scipy.optimize import least_squares

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))
from assets.robot.gas_spring import GAS_SPRING_COMPONENT_JOINT_NAMES, GAS_SPRING_PRELOAD_FORCE
from tools.sysid.filtering import lowpass
from tools.sysid.fit_curves import save_trajectory_curves
from tools.sysid.gas_spring import configure_gas_spring, enable_gas_springs, set_gas_spring_preload

ACTIVE_JOINTS = {"front": "left_front1_joint", "rear": "left_rear1_joint"}
ACTIVE_ACTUATORS = {channel: f"{joint}_ctrl" for channel, joint in ACTIVE_JOINTS.items()}
ANGLE_OFFSET_PARAMETERS = tuple(f"q_{channel}_offset" for channel in ACTIVE_JOINTS)
SPRING_JOINT = "left_spring2_joint"
WHEEL_JOINT = "left_wheel_joint"
WHEEL_ACTUATOR = f"{WHEEL_JOINT}_ctrl"
JOINT_FIELDS = ("damping", "frictionloss", "armature")
SPRING_PRELOAD_PARAMETER = "spring_preload_kn"
STATE = mujoco.mjtState.mjSTATE_FULLPHYSICS
SLIDE = mujoco.mjtJoint.mjJNT_SLIDE
OBSERVATION_FLOORS = {"rad": 0.05, "rad/s": 0.2, "m": 0.005, "m/s": 0.02}


@dataclass(frozen=True)
class SysIDConfig:
    model: Path
    data: tuple[Path, ...]
    out: Path
    initial_state: Path

    front_torque_sign: float = 1.0
    rear_torque_sign: float = 1.0
    wheel_torque_sign: float = 1.0
    sample_rate_hz: float = 500.0
    filter_cutoff_hz: float | None = None
    timestamp_grid_tolerance_s: float | None = None

    # 顺序为 damping、frictionloss、armature；转动关节用 rad，滑动关节用 m。
    active_upper_bounds: tuple[float, float, float] = (3.0, 6.0, 0.1)
    slide_upper_bounds: tuple[float, float, float] = (100.0, 100.0, 1.0)
    joint_initial_values: dict[str, float] | None = None  # 键为 <joint>.<field>
    anchor_radius_m: float = 0.005  # x、y 相对于 MJCF 标称点的最大偏移。
    fit_angle_offsets: bool = True
    angle_offset_bound_rad: float = 0.05  # q_model = q_csv + offset，初值为 0。
    fit_spring_preload: bool = False
    spring_preload_max_kn: float = 0.5

    initialize_from_log: bool = True
    reference_joint_positions: dict[str, float] | None = None
    window_seconds: float | None = None
    max_windows_per_log: int = 16
    max_iters: int = 30  # SciPy 的 max_nfev，不含有限差分回放。
    threads: int = 4
    prior_weight: float = 0.05
    fd_step: float = 1e-3  # 相对于参数搜索区间宽度。
    sensitivity_rtol: float = 1e-3


CFG = SysIDConfig(
    model=PROJECT_ROOT / "assets/robot/ngxy_infantry_v1/mjcf/left_leg.xml",
    data=(
        # PROJECT_ROOT / "logs/sysid/left_leg_multisin_angle.csv",
        # PROJECT_ROOT / "logs/sysid/left_leg_multisin_mix.csv",
        PROJECT_ROOT / "logs/sysid/left_leg_manual.csv",
    ),
    initial_state=PROJECT_ROOT / "tools/sysid/results/suspended_initial_state_v1.npz",
    out=PROJECT_ROOT / "tools/sysid/results/left_leg_manual",
    timestamp_grid_tolerance_s=0.001,
    window_seconds=2.0,
    joint_initial_values={
        "left_front1_joint.damping": 1.0,
        "left_rear1_joint.damping": 1.02,
        "left_front1_joint.frictionloss": 1.2,
        "left_rear1_joint.frictionloss": 1.2,
    },
    # 用于选择与日志一致的闭链构型，闭链残差以静置 NPZ 为参考。
    reference_joint_positions={
        "left_front1_joint": 0.3184,
        "left_front2_joint": -0.4122,
        "left_front3_joint": 0.1220,
        "left_front4_joint": -0.4118,
        "left_rear1_joint": -0.3842,
        "left_rear2_joint": 0.4150,
        "left_wheel_joint": 0.7345,
        "left_spring1_joint": -0.1060,
        "left_spring2_joint": 0.0120,
    },
)


def configure_torque_inputs(spec: mujoco.MjSpec, *, wheel_input: bool = False) -> None:
    for name in ACTIVE_ACTUATORS.values():
        spec.actuator(name).gainprm[0] = 1.0
    if wheel_input:
        actuator = spec.actuator(WHEEL_ACTUATOR)
        if actuator is None:
            actuator = spec.add_actuator(
                name=WHEEL_ACTUATOR, target=WHEEL_JOINT, trntype=mujoco.mjtTrn.mjTRN_JOINT, gear=[1, 0, 0, 0, 0, 0]
            )
        actuator.gainprm[0] = 1.0


def load_spec(path: Path, *, wheel_input: bool = False) -> mujoco.MjSpec:
    path = path.resolve()
    spec = mujoco.MjSpec.from_file(str(path))
    # 结果 XML 写在另一个目录，网格路径仍指向原模型资源。
    spec.meshdir = str((path.parent / spec.meshdir).resolve())
    configure_torque_inputs(spec, wheel_input=wheel_input)
    configure_gas_spring(spec, SPRING_JOINT)
    for index, equality in enumerate(spec.equalities):
        if equality.type != mujoco.mjtEq.mjEQ_CONNECT or equality.objtype != mujoco.mjtObj.mjOBJ_BODY:
            raise ValueError("左腿 MJCF 的 equality 必须使用 body1/body2/anchor 形式的 connect")
        if not equality.name:
            equality.name = f"connect_{index}_{equality.name1}_{equality.name2}"
    return spec


def set_joint_scalar(spec, parameter, *, joint_name, field):
    joint = spec.joint(joint_name)
    value = float(parameter.value[0])
    if field == "damping" and isinstance(joint.damping, np.ndarray):
        joint.damping[0] = value  # MuJoCo 3.10 的第一个多项式系数是线性阻尼。
    else:
        setattr(joint, field, value)


def set_anchor_coordinate(spec, parameter, *, name, index):
    spec.equality(name).data[index] = parameter.value[0]


def build_params(cfg: SysIDConfig, spec: mujoco.MjSpec, model: mujoco.MjModel) -> sysid.ParameterDict:
    params = sysid.ParameterDict()
    overrides = dict(cfg.joint_initial_values or {})
    for name in GAS_SPRING_COMPONENT_JOINT_NAMES:
        if spec.joint(name) is None:
            for field in JOINT_FIELDS:
                overrides.pop(f"{name}.{field}", None)
    joint_bounds = dict.fromkeys(ACTIVE_JOINTS.values(), cfg.active_upper_bounds)
    joint_bounds[SPRING_JOINT] = cfg.slide_upper_bounds
    for joint in spec.joints:
        if joint.type not in (mujoco.mjtJoint.mjJNT_HINGE, SLIDE):
            raise ValueError(f"只支持 hinge/slide 关节，收到 {joint.name}")
        if joint.name not in joint_bounds:
            continue

        dof = model.joint(joint.name).dofadr[0]
        values = (
            np.ravel(model.dof_damping[dof])[0],
            model.dof_frictionloss[dof],
            model.dof_armature[dof],
        )
        for field, nominal, upper in zip(JOINT_FIELDS, values, joint_bounds[joint.name], strict=True):
            key = f"{joint.name}.{field}"
            initial = overrides.pop(key, nominal)
            if not np.isfinite(upper) or not upper > 0 or not 0 <= initial <= upper:
                raise ValueError(f"{key} 的初值 {initial} 必须在 [0, {upper}] 内，且上界必须为有限正数")
            params.add(sysid.Parameter(key, initial, 0.0, upper, modifier=partial(set_joint_scalar, joint_name=joint.name, field=field)))
    if overrides:
        raise ValueError(f"joint_initial_values 含未参与辨识的参数 {sorted(overrides)}")

    for equality in spec.equalities:
        for index, (axis, nominal) in enumerate(zip("xy", equality.data[:2], strict=True)):
            params.add(
                sysid.Parameter(
                    f"{equality.name}.anchor.{axis}",
                    nominal,
                    nominal - cfg.anchor_radius_m,
                    nominal + cfg.anchor_radius_m,
                    modifier=partial(set_anchor_coordinate, name=equality.name, index=index),
                )
            )
    if cfg.fit_angle_offsets:
        bound = cfg.angle_offset_bound_rad
        if not np.isfinite(bound) or bound <= 0:
            raise ValueError("angle_offset_bound_rad 必须为有限正数")
        for name in ANGLE_OFFSET_PARAMETERS:
            params.add(sysid.Parameter(name, 0.0, -bound, bound))
    if cfg.fit_spring_preload:
        if spec.joint(SPRING_JOINT) is None:
            raise ValueError("fit_spring_preload 需要包含气弹簧的左腿模型")
        params.add(
            sysid.Parameter(
                SPRING_PRELOAD_PARAMETER, GAS_SPRING_PRELOAD_FORCE / 1000, 0.0, cfg.spring_preload_max_kn,
                modifier=lambda spec, param: set_gas_spring_preload(spec, SPRING_JOINT, 1000 * param.value[0]),
            )
        )
    return params


def angle_offsets(params: sysid.ParameterDict) -> tuple[float, ...]:
    return tuple(float(params[name].value.item()) if name in params else 0.0 for name in ANGLE_OFFSET_PARAMETERS)


def apply_saved_params(cfg: SysIDConfig, spec: mujoco.MjSpec, path: Path) -> tuple[float, ...]:
    """从新旧 NPZ 应用当前辨识范围内的参数，返回前后关节的角度偏移。"""
    with np.load(path, allow_pickle=False) as saved:
        saved_cfg = replace(
            cfg,
            fit_angle_offsets=any(name in saved for name in ANGLE_OFFSET_PARAMETERS),
            fit_spring_preload=spec.joint(SPRING_JOINT) is not None and SPRING_PRELOAD_PARAMETER in saved,
        )
        params = build_params(saved_cfg, spec, spec.compile())
        if "damping_front" in saved:
            names = {
                f"{joint}.{field}": f"{old}_{channel}"
                for channel, joint in ACTIVE_JOINTS.items()
                for field, old in zip(JOINT_FIELDS, ("damping", "friction", "armature"), strict=True)
                if field != "armature" or "armature_front" in saved or "armature_rear" in saved
            }
            if saved_cfg.fit_spring_preload:
                names[SPRING_PRELOAD_PARAMETER] = SPRING_PRELOAD_PARAMETER
            if saved_cfg.fit_angle_offsets:
                names.update((name, name) for name in ANGLE_OFFSET_PARAMETERS)
        else:
            names = {key: key for key in params.keys()}
        for key, source in names.items():
            if source not in saved:
                raise ValueError(f"{path}: 缺少参数 {source}")
            value = np.asarray(saved[source], dtype=float)
            signed = key in ANGLE_OFFSET_PARAMETERS or ".anchor." in key
            if value.size != 1 or not np.isfinite(value.item()) or (not signed and value.item() < 0):
                raise ValueError(f"{path}: 参数 {source} 超出有效范围")
            params[key].value = value.reshape(1)
            params[key].apply_modifier(spec)
    return angle_offsets(params)


def make_initial_state(model: mujoco.MjModel, path: Path, *, overrides: dict[str, float] | None = None) -> np.ndarray:
    """按关节名读取保存的静置姿态。"""
    with np.load(path, allow_pickle=False) as saved:
        if not {"left_joint_names", "left_qpos"}.issubset(saved.files):
            raise ValueError(f"{path}: 缺少 left_joint_names 或 left_qpos 初态数组")
        names, positions = saved["left_joint_names"], saved["left_qpos"]
    if names.ndim != 1 or positions.shape != names.shape or len(set(names)) != len(names) or not np.isfinite(positions).all():
        raise ValueError(f"{path}: left_joint_names 与 left_qpos 必须是匹配的一维数组，且关节名唯一、位置有限")
    q_by_name = dict(zip(names, positions, strict=True))
    q0 = model.qpos0.copy()
    for jid in range(model.njnt):
        joint = model.joint(jid)
        if joint.name not in q_by_name:
            raise ValueError(f"{path}: 缺少关节 {joint.name} 的初始位置")
        q0[joint.qposadr[0]] = q_by_name[joint.name]
    for name, q in (overrides or {}).items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0 and name in GAS_SPRING_COMPONENT_JOINT_NAMES:
            continue
        if not np.isfinite(q):
            raise ValueError(f"{name} 的初始位置必须为有限值")
        q0[model.joint(name).qposadr[0]] = q
    return sysid.create_initial_state(model, q0, np.zeros(model.nv))


def equality_rows(data):
    return data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY


def closure_error(model, state):
    data = mujoco.MjData(model)
    mujoco.mj_setState(model, data, state, STATE)
    mujoco.mj_fwdPosition(model, data)
    error = data.efc_pos[equality_rows(data)].copy()
    if not error.size:
        raise ValueError("模型缺少启用的闭链约束")
    return error


class ReplayError(ValueError):
    """首帧无法恢复闭链，或仿真未完成。"""


def project_initial_state(model, seed, target_error):
    """固定主动关节和轮轴的实测状态，以其余关节满足候选几何的约束。"""
    data = mujoco.MjData(model)
    mujoco.mj_setState(model, data, seed, STATE)
    fixed = [model.joint(name).id for name in (*ACTIVE_JOINTS.values(), WHEEL_JOINT)]
    passive = np.delete(np.arange(model.njnt), fixed)
    q_indices, dofs = model.jnt_qposadr[passive], model.jnt_dofadr[passive]
    passive_basis = np.eye(model.nv)[dofs]

    def position_residual(q):
        data.qpos[q_indices] = q
        mujoco.mj_fwdPosition(model, data)
        return data.efc_pos[equality_rows(data)] - target_error

    def closure_velocity(qvel):
        velocity = np.empty(data.nefc)
        mujoco.mj_mulJacVec(model, data, velocity, qvel)
        return velocity[equality_rows(data)]

    def jacobian(q):
        if not np.array_equal(data.qpos[q_indices], q):
            position_residual(q)
        return np.column_stack([closure_velocity(axis) for axis in passive_basis])

    fit = least_squares(position_residual, data.qpos[q_indices], jac=jacobian, gtol=1e-12)
    if not fit.success or np.max(np.abs(position_residual(fit.x))) > 1e-6:
        raise ReplayError("无法恢复首帧的闭链位置，请检查编码器坐标和参考构型")
    data.qvel[dofs] = 0
    dq, _, rank, _ = np.linalg.lstsq(jacobian(fit.x), -closure_velocity(data.qvel), rcond=1e-10)
    data.qvel[dofs] = dq
    if rank < len(dofs) or np.max(np.abs(closure_velocity(data.qvel))) > 1e-6:
        raise ReplayError("无法恢复首帧的闭链速度，请检查是否接近奇异构型")
    return sysid.create_initial_state(model, data.qpos, data.qvel)


@dataclass(frozen=True)
class Log:
    name: str
    times: np.ndarray
    controls: np.ndarray
    measurements: np.ndarray
    state_columns: tuple[int, ...]
    signals: tuple[str, ...]
    units: tuple[str, ...]


def load_log(path: Path, model: mujoco.MjModel, cfg: SysIDConfig) -> Log:
    raw = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True, dtype=float, encoding="utf-8-sig"))
    columns = raw.dtype.names or ()
    required = ("time", "torque_front", "torque_rear", "q_front", "q_rear")
    missing = [column for column in required if column not in columns]
    if missing:
        raise ValueError(f"{path}: 缺少 CSV 列 {missing}")
    if len(raw) < 10:
        raise ValueError(f"{path}: 至少需要 10 个采样点")
    times = raw["time"] - raw["time"][0]
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError(f"{path}: time 必须为有限值并严格递增")
    if cfg.timestamp_grid_tolerance_s is not None:
        grid = np.arange(len(times)) / cfg.sample_rate_hz
        error = np.max(np.abs(times - grid))
        if error > cfg.timestamp_grid_tolerance_s + 1e-9:
            raise ValueError(f"{path}: 时间戳偏离 {cfg.sample_rate_hz:g} Hz 网格 {error * 1000:.3f} ms，请检查丢帧或采样率")
        times = grid

    def filtered(column):
        try:
            return lowpass(times, raw[column], cfg.sample_rate_hz, cfg.filter_cutoff_hz)
        except ValueError as exc:
            raise ValueError(f"{path}: {column}: {exc}") from exc

    ctrl = np.zeros((len(times), model.nu))
    for channel, actuator in (ACTIVE_ACTUATORS | {"wheel": WHEEL_ACTUATOR}).items():
        if f"torque_{channel}" in columns:
            ctrl[:, model.actuator(actuator).id] = getattr(cfg, f"{channel}_torque_sign") * filtered(f"torque_{channel}")

    observations = []
    state_columns = []
    signals = []
    units = []
    aliases = {joint: channel for channel, joint in ACTIVE_JOINTS.items()}
    for jid in range(model.njnt):
        joint = model.joint(jid)
        channel = aliases.get(joint.name, joint.name.removeprefix("left_").removesuffix("_joint"))
        q_column, dq_column = f"q_{channel}", f"dq_{channel}"
        if q_column not in columns and dq_column not in columns:
            continue
        unit = "m" if joint.type[0] == SLIDE else "rad"
        if q_column in columns:
            if not np.isfinite(raw[q_column]).all():
                raise ValueError(f"{path}: {q_column} 含非有限值")
            observations.append(raw[q_column])
            state_columns.append(1 + joint.qposadr[0])
            signals.append(f"{joint.name}_qpos")
            units.append(unit)
        speed = filtered(dq_column) if dq_column in columns else np.gradient(filtered(q_column), times)
        observations.append(speed)
        state_columns.append(1 + model.nq + joint.dofadr[0])
        signals.append(f"{joint.name}_qvel")
        units.append(f"{unit}/s")

    if "torque_wheel" in columns and not {"q_wheel", "dq_wheel"}.intersection(columns):
        raise ValueError(f"{path}: torque_wheel 需要配套 q_wheel 或 dq_wheel")
    return Log(path.stem, times, ctrl, np.column_stack(observations), tuple(state_columns), tuple(signals), tuple(units))


@dataclass(frozen=True)
class Replay:
    log: Log
    rows: slice
    ctrl: np.ndarray
    seed: np.ndarray
    samples: np.ndarray
    scale: np.ndarray


def prepare_replays(log: Log, model, reference, cfg: SysIDConfig) -> list[Replay]:
    times = log.times
    n = len(times)
    if cfg.window_seconds is None or times[-1] <= cfg.window_seconds:
        starts = [0]
    else:
        count = min(cfg.max_windows_per_log, int(np.ceil(times[-1] / cfg.window_seconds)))
        latest = int(np.searchsorted(times, times[-1] - cfg.window_seconds, side="right")) - 1
        starts = np.unique(np.linspace(0, latest, count, dtype=int))

    dt = model.opt.timestep
    replays = []
    for start in starts:
        end = n if cfg.window_seconds is None else np.searchsorted(times, times[start] + cfg.window_seconds + 1e-12, side="right")
        rows = slice(start, end)
        observed = log.measurements[rows]
        samples = (times[rows] - times[start]) / dt
        nstep = int(np.ceil(samples[-1] - 1e-9))
        if nstep < 1:
            raise ValueError(f"{log.name}: 辨识窗口短于一个仿真步")
        grid = np.arange(nstep) * dt + times[start]
        ctrl = np.column_stack([np.interp(grid, times, column) for column in log.controls.T])
        seed = reference.copy()
        if cfg.initialize_from_log:
            seed[list(log.state_columns)] = observed[0]

        # 以运动幅值归一化，并为静止或接近零的通道提供量纲相关的下限。
        floors = np.array([OBSERVATION_FLOORS[unit] for unit in log.units])
        scale = np.maximum(np.std(observed[1:], axis=0), floors) * np.sqrt(len(observed) - 1)
        replays.append(Replay(log, rows, ctrl, seed, np.clip(samples, 0, nstep), scale))
    return replays


def predict(model, replays, engine, datas, target_error, *, q_offsets=(0.0, 0.0)):
    state_offsets = np.zeros(mujoco.mj_stateSize(model, STATE))
    state_offsets[[1 + model.joint(name).qposadr[0] for name in ACTIVE_JOINTS.values()]] = q_offsets
    predictions = [None] * len(replays)
    groups = {}
    for index, replay in enumerate(replays):
        groups.setdefault(len(replay.ctrl), []).append(index)
    for nstep, indices in groups.items():
        batch = [replays[index] for index in indices]
        states = []
        for replay in batch:
            try:
                state = replay.seed
                if target_error is not None:
                    state = project_initial_state(model, state + state_offsets, target_error)
            except ReplayError as exc:
                raise ReplayError(f"{replay.log.name} t={replay.log.times[replay.rows.start]:.3f} s: {exc}") from exc
            states.append(state)
        result, _ = engine.rollout(model, datas, np.array(states), np.stack([replay.ctrl for replay in batch]))
        expected_time = np.arange(1, nstep + 1) * model.opt.timestep
        for index, replay, initial, sim in zip(indices, batch, states, result, strict=True):
            if not np.isfinite(sim).all() or not np.allclose(sim[:, 0], expected_time, atol=1e-9, rtol=0):
                raise ReplayError(f"{replay.log.name} t={replay.log.times[replay.rows.start]:.3f} s: 仿真提前停止或出现非有限状态")
            values = np.vstack((initial, sim))[:, replay.log.state_columns]
            # 将模型位置转回编码器坐标，比较和绘图均以原始观测为准。
            values -= state_offsets[list(replay.log.state_columns)]
            grid = np.arange(nstep + 1)
            predictions[index] = np.column_stack([np.interp(replay.samples, grid, column) for column in values.T])
    return predictions


def fit(cfg, spec, model, params, replays, target_error):
    nominal = params.as_nominal_vector()
    low, high = params.get_bounds()
    widths = high - low
    x0 = (nominal - low) / widths
    residual_size = sum((len(replay.samples) - 1) * len(replay.log.signals) for replay in replays)

    n_threads = min(cfg.threads, len(replays))
    data_jac = None
    with rollout.Rollout(nthread=n_threads if n_threads > 1 else 0) as engine:
        datas = [mujoco.MjData(model) for _ in range(n_threads)]

        def replay_at(x):
            params.update_from_vector(low + widths * x)
            candidate = enable_gas_springs(sysid.apply_param_modifiers(params, spec.copy()))
            return predict(candidate, replays, engine, datas, target_error, q_offsets=angle_offsets(params))

        def data_residual(predictions):
            return np.concatenate(
                [((sim[1:] - replay.log.measurements[replay.rows][1:]) / replay.scale).ravel()
                 for replay, sim in zip(replays, predictions, strict=True)]
            )

        def residual(x):
            try:
                values = data_residual(replay_at(x))
            except ReplayError:
                # 保持残差维数固定，让求解器收缩到可回放的范围。
                values = np.full(residual_size, 1e3 / np.sqrt(residual_size))
            return np.r_[values, cfg.prior_weight * (x - x0)]

        def jacobian(x):
            nonlocal data_jac
            base = residual(x)
            steps = np.where(x <= 0.5, cfg.fd_step, -cfg.fd_step)
            jac = np.column_stack([(residual(x + delta) - base) / step for delta, step in zip(np.diag(steps), steps, strict=True)])
            data_jac = jac[:residual_size].copy()
            return jac

        before = replay_at(x0)
        result = least_squares(
            residual, x0, jac=jacobian, bounds=(0.0, 1.0),
            loss="soft_l1", max_nfev=cfg.max_iters, verbose=2,
        )
        after = replay_at(result.x)

    return result, data_jac, before, after


def save_results(cfg, spec, params, result, data_jac, replays, before, after):
    # 只用数据项判断局部可辨识性，先验不能为观测补秩。
    _, singular, vectors = np.linalg.svd(data_jac, full_matrices=False)
    resolved = vectors[singular > singular[0] * cfg.sensitivity_rtol]
    null_fraction = np.clip(1 - np.sum(resolved**2, axis=0), 0, 1)
    weak = null_fraction > 0.1
    keys = params.keys()
    summary = {
        "converged": bool(result.success),
        "message": result.message,
        "function_evaluations": result.nfev,
        "optimality": float(result.optimality),
        "parameters_at_bounds": [key for key, hit in zip(keys, result.active_mask, strict=True) if hit],
        "local_data_jacobian_rank": len(resolved),
        "parameter_count": len(keys),
        "joint_angle_offsets_rad": dict(zip(ACTIVE_JOINTS, angle_offsets(params), strict=True)),
        "singular_values": singular.tolist(),
        "weak_or_coupled_parameters": [key for key, flagged in zip(keys, weak, strict=True) if flagged],
        "unresolved_direction_fraction": dict(zip(keys, null_fraction.tolist(), strict=True)),
        "windows": [],
    }
    plotted = []
    units_by_signal = {}
    seen = set()
    for replay, initial, fitted in zip(replays, before, after, strict=True):
        log = replay.log
        actual = log.measurements[replay.rows]
        times = log.times[replay.rows]
        summary["windows"].append({
            "log": log.name,
            "start_s": float(times[0]),
            "end_s": float(times[-1]),
            "rmse_before": dict(zip(log.signals, np.sqrt(np.mean((initial[1:] - actual[1:])**2, axis=0)).tolist(), strict=True)),
            "rmse_after": dict(zip(log.signals, np.sqrt(np.mean((fitted[1:] - actual[1:])**2, axis=0)).tolist(), strict=True)),
        })
        if id(log) not in seen:
            plotted.append((log.name, log.signals, [(times, values) for values in (actual, initial, fitted)]))
            units_by_signal.update(zip(log.signals, log.units, strict=True))
            seen.add(id(log))

    cfg.out.mkdir(parents=True, exist_ok=True)
    fitted_spec = sysid.apply_param_modifiers_spec(params, spec.copy())
    fitted_spec.compile()
    fitted_spec.to_file(str(cfg.out / "left_leg_closed_chain.xml"))
    fitted = {key: param.value for key, param in params.items()}
    np.savez(cfg.out / "identified_params.npz", **fitted)
    params.save_to_disk(cfg.out / "params_x_hat.yaml")
    initial_params = params.copy()
    initial_params.update_from_vector(initial_params.as_nominal_vector())
    initial_params.save_to_disk(cfg.out / "params_x_0.yaml")
    (cfg.out / "fit_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    save_trajectory_curves(cfg.out, "left_leg_closed_chain", plotted, units_by_signal)
    print(f"[result] 数据雅可比有效秩 {len(resolved)}/{len(keys)}，收敛={result.success}")
    for key, value, flagged in zip(keys, fitted.values(), weak, strict=True):
        print(f"  {key:40s} {value.item(): .8g}" + ("  数据约束较弱或与其他参数耦合" if flagged else ""))
    print(f"[done] {cfg.out}")


def validate_config(cfg):
    if not cfg.data:
        raise ValueError("CFG.data 至少需要一个 CSV 文件")
    if cfg.max_iters < 1 or cfg.threads < 1 or cfg.max_windows_per_log < 1:
        raise ValueError("max_iters、threads 和 max_windows_per_log 必须为正整数")
    if not np.isfinite(cfg.sample_rate_hz) or cfg.sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz 必须为有限正数")
    if cfg.timestamp_grid_tolerance_s is not None and not 0 <= cfg.timestamp_grid_tolerance_s <= 0.5 / cfg.sample_rate_hz:
        raise ValueError("timestamp_grid_tolerance_s 必须介于零和半个采样周期之间")
    if cfg.window_seconds is not None and (not cfg.initialize_from_log or not np.isfinite(cfg.window_seconds) or cfg.window_seconds <= 0):
        raise ValueError("window_seconds 必须为有限正数，并启用 initialize_from_log")
    if any(sign not in (-1, 1) for sign in (cfg.front_torque_sign, cfg.rear_torque_sign, cfg.wheel_torque_sign)):
        raise ValueError("力矩方向系数必须为 +1 或 -1")
    if not 0 < cfg.fd_step < 0.5 or not 0 < cfg.sensitivity_rtol < 1:
        raise ValueError("fd_step 和 sensitivity_rtol 必须分别位于 (0, 0.5) 和 (0, 1)")
    if not np.isfinite(cfg.anchor_radius_m) or cfg.anchor_radius_m <= 0 or not np.isfinite(cfg.prior_weight) or cfg.prior_weight < 0:
        raise ValueError("anchor_radius_m 必须为有限正数，prior_weight 必须为有限非负数")
    if cfg.fit_spring_preload and not GAS_SPRING_PRELOAD_FORCE / 1000 <= cfg.spring_preload_max_kn < np.inf:
        raise ValueError("spring_preload_max_kn 必须为有限值且不小于标称预紧力")


def main(cfg: SysIDConfig = CFG):
    validate_config(cfg)
    wheel_input = False
    for path in cfg.data:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            header = next(csv.reader(stream), ())
            wheel_input |= any(column.strip() == "torque_wheel" for column in header)
    spec = load_spec(cfg.model, wheel_input=wheel_input)
    model = spec.compile()
    params = build_params(cfg, spec, model)
    rest = make_initial_state(model, cfg.initial_state)
    target = closure_error(model, rest) if cfg.initialize_from_log else None
    reference = make_initial_state(model, cfg.initial_state, overrides=cfg.reference_joint_positions) if cfg.initialize_from_log else rest

    replays = []
    for path in cfg.data:
        log = load_log(path, model, cfg)
        windows = prepare_replays(log, model, reference, cfg)
        replays.extend(windows)
        print(f"[data] {path.name}: {len(log.times)} 帧，{len(windows)} 个回放窗口，{len(log.signals)} 路观测")
    print(f"[model] {cfg.model} · {model.njnt} 个关节 · {model.neq} 个闭链约束 · {params.size} 个待估计量", flush=True)
    result, data_jac, before, after = fit(cfg, spec, model, params, replays, target)
    save_results(cfg, spec, params, result, data_jac, replays, before, after)


if __name__ == "__main__":
    main()
