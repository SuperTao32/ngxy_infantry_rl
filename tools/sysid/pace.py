"""从双通道实测日志做固定基座的 PACE 辨识和验证。"""

from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import csv
from dataclasses import dataclass
import json
import math
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np
import yaml

from tools.sysid.filtering import align_sample_grid
from tools.sysid.fit_curves import save_trajectory_curves
from tools.sysid.gas_spring import enable_gas_springs
from tools.sysid.models import load_suspended_spec, make_leg_initial_state, set_joint_scalar
from tools.sysid.optimization import FitParameters, configure_optimizer, optimizer_method, run_population
from tools.sysid.targets import MODEL_DIR, PROJECT_ROOT, RESULTS_DIR, active_joints, channels_for, drive_actuators, reference_columns

MECHANICS = {"armature": "dof_armature", "damping": "dof_damping", "friction": "dof_frictionloss"}
BAD_LOSS = 1e30


@dataclass(frozen=True)
class Trial:
    path: Path
    time: np.ndarray
    reference: np.ndarray
    observed: np.ndarray


def load_trial(path, target, log_dt, tolerance):
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        columns = [name.strip().replace("[0]", "_0").replace("[1]", "_1").removesuffix("[2]")
                   for name in next(reader, ())]
        rows = [row for row in reader if any(field.strip() for field in row)]
    if len(rows) < 10:
        raise ValueError(f"{path}: 至少需要 10 帧")
    if len(set(columns)) != len(columns) or any(len(row) != len(columns) for row in rows):
        raise ValueError(f"{path}: CSV 列名重复或数据列数与表头不一致，含逗号的数组须加双引号")
    indices = {name: index for index, name in enumerate(columns)}
    channels = channels_for(target)
    time_name = "time_ms" if "time_ms" in indices else "time"

    def column(name):
        if name not in indices:
            raise ValueError(f"缺少 {name} 列")
        return np.array([float(row[indices[name]]) if row[indices[name]].strip() else np.nan for row in rows])

    def vector(name, legacy_names, *, derivative=None):
        if name in indices:
            values = np.asarray([json.loads(row[indices[name]]) for row in rows], dtype=float)
            if values.shape != (len(rows), 2):
                raise ValueError(f"{name} 每帧须包含两个数值")
            return values
        names = (f"{name}_0", f"{name}_1")
        if any(field in indices for field in names):
            return np.column_stack([column(field) for field in names])
        return np.column_stack([
            derivative[:, i] if derivative is not None and field not in indices else column(field)
            for i, field in enumerate(legacy_names)
        ])

    try:
        time = column(time_name)
        if not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
            raise ValueError("时间戳须为有限值且严格递增，请检查重启、回绕或重复帧")
        time = (time - time[0]) / (1000 if time_name == "time_ms" else 1)
        time = align_sample_grid(time, 1 / log_dt, path, tolerance_s=tolerance)
        ref = vector("ref", reference_columns(target))
        q = vector("q", tuple(f"q_{channel}" for channel in channels))
        dq_names = tuple(f"dq_{channel}" for channel in channels)
        # 旧版命名的秒制日志允许缺省速度，用连续角度估算。
        is_legacy = time_name == "time" and set(reference_columns(target)) <= indices.keys()
        legacy_dq = np.gradient(q, time, axis=0) if is_legacy and not set(dq_names) <= indices.keys() else None
        dq = vector("dq", dq_names, derivative=legacy_dq)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    observed = np.column_stack((q, dq))
    if not np.isfinite(ref).all() or not np.isfinite(observed).all():
        raise ValueError(f"{path}: 参考或反馈包含非有限数")
    return Trial(path, time, ref, observed)


def pair(value, name, *, positive=False):
    values = np.asarray(value, dtype=float)
    if values.ndim == 0:
        values = np.repeat(values, 2)
    if values.shape != (2,) or not np.isfinite(values).all() or np.any(values < 0) or (positive and np.any(values == 0)):
        raise ValueError(f"{name} 须为{'正' if positive else '非负'}的有限标量或两个值")
    return values


class InvalidRollout(ValueError):
    pass


class ClosedLoop:
    def __init__(self, config):
        self.target = config["target"]
        self.channels = channels_for(self.target)
        self.is_wheels = self.target == "wheels"
        self.control_dt = float(config["control_dt"])
        self.log_dt = float(config.get("log_dt", self.control_dt))
        self.substeps = config.get("physics_substeps", 2)
        if (not math.isfinite(self.control_dt) or self.control_dt <= 0 or not math.isfinite(self.log_dt)
                or self.log_dt <= 0 or type(self.substeps) is not int or self.substeps < 1):
            raise ValueError("control_dt、log_dt 须为有限正数，physics_substeps 须为正整数")
        ratio = self.log_dt / self.control_dt
        self.ticks_per_sample = round(ratio)
        if self.ticks_per_sample < 1 or not math.isclose(ratio, self.ticks_per_sample, abs_tol=1e-9, rel_tol=0):
            raise ValueError("log_dt 须为 control_dt 的正整数倍")
        self.timestamp_tolerance = config.get("timestamp_tolerance_s")
        self.delay_mode = config.get("delay_mode", "command")
        if self.delay_mode not in ("command", "effort"):
            raise ValueError("delay_mode 须为 command 或 effort")
        control = config["control"]
        self.kp = np.zeros(2) if self.is_wheels else pair(control["kp"], "control.kp", positive=True)
        self.kd = pair(control["kd"], "control.kd", positive=self.is_wheels)
        self.effort = pair(control["effort_limit"], "control.effort_limit", positive=True)
        self.scale = pair(control.get("torque_scale", 1), "control.torque_scale", positive=True)
        time_constant = pair(control.get("time_constant_s", 0), "control.time_constant_s")
        self.response = np.ones(2)
        nonzero = time_constant > 0
        self.response[nonzero] = -np.expm1(-self.control_dt / time_constant[nonzero])
        self.stall = None
        if "stall_torque_nm" in control or "no_load_speed_rad_s" in control:
            self.stall = pair(control["stall_torque_nm"], "control.stall_torque_nm", positive=True)
            speed_limit = pair(control["no_load_speed_rad_s"], "control.no_load_speed_rad_s", positive=True)
            self.back_emf = self.stall / speed_limit

        self.joints = active_joints(self.target)
        actuators = drive_actuators(self.target)
        self.spec = load_suspended_spec(self.target, Path(config["model"]))

        self.spec.option.timestep = self.control_dt / self.substeps
        self.model = enable_gas_springs(self.spec.compile())
        self.data = mujoco.MjData(self.model)
        if not np.isin(self.model.jnt_type, (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)).all():
            raise ValueError("辨识须使用固定基座的悬空模型")
        joints = [self.model.joint(self.joints[channel]).id for channel in self.channels]
        self.motors = [self.model.actuator(actuators[channel]).id for channel in self.channels]
        self.qpos = self.model.jnt_qposadr[joints]
        self.dofs = self.model.jnt_dofadr[joints]
        self.gear = self.model.actuator_gear[self.motors, 0]
        if (np.any(self.gear == 0) or np.any(self.model.actuator_trntype[self.motors] != mujoco.mjtTrn.mjTRN_JOINT)
                or not np.array_equal(self.model.actuator_trnid[self.motors, 0], joints)):
            raise ValueError("主动执行器须连接对应的关节，且传动比不能为零")
        for limits, enabled in ((self.model.actuator_forcerange, self.model.actuator_forcelimited),
                                (self.model.actuator_ctrlrange, self.model.actuator_ctrllimited)):
            for index, motor in enumerate(self.motors):
                if enabled[motor] and self.effort[index] > min(-limits[motor, 0], limits[motor, 1]) * abs(self.gear[index]) + 1e-9:
                    raise ValueError(f"control.effort_limit 超出 {self.channels[index]} 的 MJCF 执行器范围")

    def trial(self, path):
        return load_trial(path, self.target, self.log_dt, self.timestamp_tolerance)

    def nominal_parameters(self):
        params = {f"{name}_{channel}": float(getattr(self.model, field)[dof])
                  for name, field in MECHANICS.items() for channel, dof in zip(self.channels, self.dofs, strict=True)}
        if not self.is_wheels:
            params.update({f"encoder_bias_{channel}": 0.0 for channel in self.channels})
        return params | {"delay_steps": 0}

    def simulate(self, params, trial):
        model, data = self.model, self.data
        for name, field in MECHANICS.items():
            getattr(model, field)[self.dofs] = [params[f"{name}_{channel}"] for channel in self.channels]
        mujoco.mj_setConst(model, data)
        mujoco.mj_resetData(model, data)
        bias = np.array([params.get(f"encoder_bias_{channel}", 0.0) for channel in self.channels])
        angle = trial.observed[0, :2] - bias
        if self.is_wheels:
            data.qpos[self.qpos] = angle
        else:
            try:
                initial = make_leg_initial_state(model, self.target, angle)
            except ValueError as exc:
                raise InvalidRollout(str(exc)) from exc
            mujoco.mj_setState(model, data, initial, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        # 录制从静止开始。循环第 k 拍先记录状态，再用第 k 拍参考推进。
        delay = round(params["delay_steps"])
        stride = self.ticks_per_sample
        ticks = (len(trial.time) - 1) * stride
        prediction = np.empty_like(trial.observed)
        history = np.empty((min(delay, ticks) + 1, 2)) if self.delay_mode == "effort" else None
        torque = np.zeros(2)
        for tick in range(ticks):
            row, sub_tick = divmod(tick, stride)
            position = data.qpos[self.qpos] + bias
            velocity = data.qvel[self.dofs]
            if sub_tick == 0:
                prediction[row, :2] = position
                prediction[row, 2:] = velocity
            ref = trial.reference[max(0, tick - delay) // stride] if history is None else trial.reference[row]
            demand = self.kd * (ref - velocity) if self.is_wheels else self.kp * (ref - position) - self.kd * velocity
            if self.stall is None:
                demand = np.clip(self.scale * demand, -self.effort, self.effort)
            else:
                offset = self.back_emf * velocity
                low = np.clip(-self.stall - offset, -self.effort, self.effort)
                high = np.clip(self.stall - offset, -self.effort, self.effort)
                demand = np.clip(self.scale * demand, low, high)
            if history is not None:
                history[tick % len(history)] = demand
                demand = history[max(0, tick - delay) % len(history)]
            if tick == 0:
                torque[:] = demand
            else:
                torque += self.response * (demand - torque)
            data.ctrl[self.motors] = torque / self.gear
            mujoco.mj_step(model, data, nstep=self.substeps)
            if data.ncon or abs(data.time - (tick + 1) * self.control_dt) > 0.5 * self.control_dt:
                raise InvalidRollout("悬空仿真发生接触或被 MuJoCo 重置")
        prediction[-1, :2] = data.qpos[self.qpos] + bias
        prediction[-1, 2:] = data.qvel[self.dofs]
        if not np.isfinite(prediction).all():
            raise InvalidRollout("仿真状态包含非有限值")
        return prediction

    def score(self, trial, prediction):
        columns = slice(2, 4) if self.is_wheels else slice(0, 2)
        return float(np.mean(np.sum((prediction[:, columns] - trial.observed[:, columns]) ** 2, axis=1)))

    def export_model(self, params, path):
        spec = self.spec.copy()
        for name, field in MECHANICS.items():
            for channel in self.channels:
                set_joint_scalar(spec.joint(self.joints[channel]), field.removeprefix("dof_"), params[f"{name}_{channel}"])
        # MuJoCo serializes the compiled model, so compile after changing the spec.
        spec.compile()
        spec.to_file(str(path))


def score_trials(simulator, params, trials):
    try:
        loss = float(np.mean([simulator.score(trial, simulator.simulate(params, trial)) for trial in trials]))
    except InvalidRollout:
        return BAD_LOSS
    return loss if math.isfinite(loss) else BAD_LOSS


_WORKER = None


def init_worker(config, trials):
    global _WORKER
    _WORKER = ClosedLoop(config), trials


def worker_score(params):
    simulator, trials = _WORKER
    return score_trials(simulator, params, trials)


def summarize(out, simulator, trials, baseline, fitted, group):
    signals = tuple(f"{quantity}_{channel}" for quantity in ("q", "dq") for channel in simulator.channels)
    if simulator.is_wheels:
        signals = signals[2:]
    units = {name: "rad/s" if name.startswith("dq_") else "rad" for name in signals}
    plots, metrics = [], []
    for index, trial in enumerate(trials, start=1):
        try:
            before = simulator.simulate(baseline, trial)
            after = simulator.simulate(fitted, trial)
        except InvalidRollout as exc:
            raise ValueError(f"{trial.path}: {exc}") from exc
        columns = slice(2, 4) if simulator.is_wheels else slice(0, 4)
        values = (trial.observed[:, columns], before[:, columns], after[:, columns])
        plots.append((trial.path.stem, signals, [(trial.time, array) for array in values]))
        scores = {"loss_before": simulator.score(trial, before), "loss_after": simulator.score(trial, after)}
        rmse = np.sqrt(np.mean((values[-1] - values[0]) ** 2, axis=0))
        metrics.append({"file": str(trial.path), **scores, "rmse_after": dict(zip(signals, map(float, rmse), strict=True))})
        header = ["time", *reference_columns(simulator.target)]
        header.extend(f"{source}_{signal}" for source in ("real", "before", "after") for signal in signals)
        trace = np.column_stack((trial.time, trial.reference, *values))
        np.savetxt(out / f"{group}_{index:02d}_{trial.path.stem}.csv", trace, delimiter=",", header=",".join(header), comments="")
        print(f"[{group}] {trial.path.name}  {scores['loss_before']:.6g} -> {scores['loss_after']:.6g}", flush=True)
    if plots:
        save_trajectory_curves(out, simulator.target, plots, units, filename_prefix=f"{group}_curves", measured_label="Measured")
    return metrics


def fit(config, training_paths, validation_paths, out):
    simulator = ClosedLoop(config)
    target = simulator.target
    training = [simulator.trial(path) for path in training_paths]
    validation = [simulator.trial(path) for path in validation_paths]

    nominal = simulator.nominal_parameters()
    signed = [name for name in nominal if name.startswith("encoder_bias_")]
    configured = config.get("parameters", {}).copy()
    for name in (*MECHANICS, "encoder_bias"):
        if name in configured and f"{name}_{simulator.channels[0]}" in nominal:
            shared = configured.pop(name)
            for channel in simulator.channels:
                configured.setdefault(f"{name}_{channel}", shared)
    unknown = configured.keys() - nominal.keys()
    if unknown:
        raise ValueError(f"{target} 不支持的参数 {sorted(unknown)}")
    space = FitParameters(tuple(nominal), nominal | configured, signed=signed)
    delay_index = space.names.index("delay_steps")
    if not float(space.minimum[delay_index]).is_integer() or not float(space.maximum[delay_index]).is_integer():
        raise ValueError("delay_steps 的值与边界须为整数底层拍")

    def decode(candidate):
        params = dict(zip(space.names, map(float, space.decode(candidate)), strict=True))
        params["delay_steps"] = round(params["delay_steps"])
        return params

    x0 = space.encode(np.array(list(nominal.values())))
    baseline = decode(x0)
    initial_loss = score_trials(simulator, baseline, training)
    if initial_loss >= BAD_LOSS:
        # 说明名义闭链初态或模型的问题，避免把坏模型交给优化器。
        for trial in training:
            simulator.simulate(baseline, trial)
        raise ValueError("基线仿真未产生有限损失")

    settings = configure_optimizer({"method": "cma_es", "population_size": 16, "max_iterations": 60, "workers": 4} | config.get("optimizer", {}))
    if settings["device"] != "cpu":
        raise ValueError("PACE 闭链回放使用 MuJoCo CPU，可通过 optimizer.workers 并行")
    method = optimizer_method(settings["method"], space.dimension)
    out.mkdir(parents=True, exist_ok=True)
    pool = nullcontext()
    if settings["workers"] > 1 and space.dimension:
        pool = ProcessPoolExecutor(max_workers=settings["workers"], mp_context=get_context("spawn"),
                                   initializer=init_worker, initargs=(config, training))
    print(f"[fit] {target} / {method} / initial loss {initial_loss:.6g} / {space.free_names}", flush=True)
    with pool as executor, (out / "loss_history.csv").open("w", newline="", encoding="utf-8") as log:
        writer = csv.writer(log)
        writer.writerow(("generation", "best_loss", "mean_loss", *space.names))
        generation = 0

        def record(candidate, loss, population):
            nonlocal generation
            generation += 1
            writer.writerow((generation, loss, float(np.mean(population)), *decode(candidate).values()))
            log.flush()
            if generation == 1 or generation % 10 == 0:
                print(f"[fit] generation {generation}: {loss:.6g}", flush=True)

        def score_population(candidates):
            params = list(map(decode, candidates))
            if executor is not None:
                return list(executor.map(worker_score, params))
            return [score_trials(simulator, values, training) for values in params]

        solution, loss = run_population(settings, space.dimension, score_population, record)
    fitted = decode(solution) if loss < initial_loss else baseline
    final_loss = min(loss, initial_loss)
    delay_s = fitted["delay_steps"] * simulator.control_dt
    print(f"\n[result] {target}  train loss {initial_loss:.6g} -> {final_loss:.6g}", flush=True)
    print(yaml.safe_dump({"parameters": fitted, "delay_s": delay_s}, sort_keys=False).rstrip(), flush=True)
    simulator.export_model(fitted, out / "identified_model.xml")
    result = {
        "config": config, "optimizer_used": method, "baseline_parameters": baseline, "parameters": fitted,
        "delay_s": delay_s,
        "objective": "wheel_velocity_mse_sum" if simulator.is_wheels else "joint_position_mse_sum",
        "train_loss_before": initial_loss, "train_loss_after": final_loss,
        "train": summarize(out, simulator, training, baseline, fitted, "train"),
        "validation": summarize(out, simulator, validation, baseline, fitted, "validation"),
    }
    params_path = out / "identified_params.yaml"
    params_path.write_text(yaml.safe_dump(result, sort_keys=False), encoding="utf-8")
    print(f"[params] {params_path}", flush=True)


def run_config(config):
    target = config["target"]
    channels_for(target)
    datasets = config.get("datasets", {})
    paths = (datasets.get("train", []), datasets.get("validation", []))
    if any(not isinstance(group, list) for group in paths):
        raise ValueError("datasets.train 和 datasets.validation 须为 CSV 路径列表")
    train, validation = ([(PROJECT_ROOT / file).resolve() for file in group] for group in paths)
    if len(set(train + validation)) != len(train) + len(validation):
        raise ValueError("每份日志只列一次，拟合和验证日志须为不同文件")

    replay_params = config.get("replay_params")
    if replay_params:
        if train or not validation:
            raise ValueError("回放时清空 datasets.train，并在 datasets.validation 填写要回放的 CSV")
        saved = yaml.safe_load((PROJECT_ROOT / replay_params).read_text(encoding="utf-8"))
        simulator = ClosedLoop(saved["config"])
        if simulator.target != target:
            raise ValueError(f"{target} 配置与保存的参数对象 {simulator.target} 不一致")
        out = PROJECT_ROOT / config.get("output", RESULTS_DIR / f"pace_{target}" / "replay")
        trials = [simulator.trial(path) for path in validation]
        out.mkdir(parents=True, exist_ok=True)
        metrics = summarize(out, simulator, trials, saved["baseline_parameters"], saved["parameters"], "replay")
        (out / "metrics.yaml").write_text(yaml.safe_dump(metrics, sort_keys=False), encoding="utf-8")
        return

    if not train:
        raise ValueError("在 datasets.train 中填写拟合用的 CSV")
    model_path = PROJECT_ROOT / config.get("model", MODEL_DIR / f"{target}.xml")
    config = config | {"model": str(model_path.resolve())}
    out = PROJECT_ROOT / config.get("output", RESULTS_DIR / f"pace_{target}")
    fit(config, train, validation, out)


def run_from_yaml(path: Path, targets: tuple[str, ...]):
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("配置须为 YAML 映射")
        if config.get("target") not in targets:
            raise ValueError(f"target 须为 {', '.join(targets)} 之一")
        run_config(config)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError) as exc:
        raise SystemExit(f"SysID: {path}: {exc}") from exc


if __name__ == "__main__":
    raise SystemExit("请填写部件的 config.yaml，再运行对应的单腿或双轮入口，见 tools/sysid/README.md")
