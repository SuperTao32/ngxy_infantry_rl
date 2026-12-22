"""用单电机 Sysid_log 辨识等效惯量、关节摩擦和一阶力矩响应。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import csv
import math
from pathlib import Path
import sys
import warnings

import mujoco
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))
from tools.sysid.optimization import FitParameters, configure_optimizer, optimizer_method, run_population
from tools.sysid.targets import RESULTS_DIR, SINGLE_MOTOR_FIELDS


PARAM_NAMES = ("armature", "damping", "frictionloss", "time_constant")
BODY_INERTIA = 1e-8  # 从 armature 中扣除占位转子的惯量。
BAD_LOSS = 1e20
LOG_SIGNALS = ("position", "velocity", "torque")

MJCF = """
<mujoco model="motor_sysid">
    <compiler angle="radian"/>
    <option gravity="0 0 0" integrator="Euler" solver="Newton" iterations="50" tolerance="1e-10"/>
    <worldbody>
        <body name="rotor">
            <inertial pos="0 0 0" mass="0.001" diaginertia="1e-8 1e-8 1e-8"/>
            <joint name="motor_joint" type="hinge" axis="0 0 1" limited="false"/>
        </body>
    </worldbody>
    <actuator>
        <motor name="motor" joint="motor_joint" gear="1" ctrllimited="false" forcelimited="false"/>
    </actuator>
</mujoco>
"""


def _elapsed_time(path, timestamps, unit):
    if unit in ("us", "ms"):
        if np.any((timestamps < 0) | (timestamps >= 2**32) | (timestamps != np.floor(timestamps))):
            raise ValueError(f"{path}: timestamps in {unit} must be uint32 values")
        ticks = timestamps.astype(np.int64)
        deltas = np.diff(ticks) % 2**32
        if np.any(deltas >= 2**31):
            raise ValueError(f"{path}: timestamp moved backwards, split separate recording rounds into separate files")
        ticks_per_second = 1_000_000.0 if unit == "us" else 1000.0
        return np.r_[0, deltas.cumsum()] / ticks_per_second
    if unit == "s":
        if np.any(np.diff(timestamps) < 0):
            raise ValueError(f"{path}: timestamp moved backwards, split separate recording rounds into separate files")
        return timestamps - timestamps[0]
    raise ValueError(f"{path}: timestamp_unit must be 'us', 'ms', or 's'")


def load_dataset(path, load_inertia, physics_dt, *, timestamp_unit=None, max_gap_s=0.1, initial_torque=None):
    path = Path(path)
    with path.open(encoding="utf-8-sig") as stream:
        if not stream.readline().strip():
            raise ValueError(f"{path}: missing CSV header")
        stream.seek(0)
        raw = np.genfromtxt(stream, delimiter=",", names=True, dtype=np.float64, ndmin=1)
    names = raw.dtype.names or ()
    if raw.size < 3:
        raise ValueError(f"{path}: at least three samples are required")

    firmware_fields = SINGLE_MOTOR_FIELDS[1:]
    is_firmware_log = any(field in names for field in firmware_fields)
    time_field = "time" if is_firmware_log and "timestamp" not in names else "timestamp"
    value_fields = firmware_fields if is_firmware_log else ("ref_torque", "position", "velocity")
    feedback_field = "tau_fdb" if is_firmware_log else "feedback_torque"
    fields = (time_field, *value_fields)
    if feedback_field in names and feedback_field not in fields:
        fields = (*fields, feedback_field)
    for field in fields:
        if field not in names:
            raise ValueError(f"{path}: missing column {field}")
        if not np.isfinite(raw[field]).all():
            raise ValueError(f"{path}: column {field} contains missing or nonfinite values")

    default_unit = "us" if is_firmware_log and time_field == "timestamp" else "s"
    unit = timestamp_unit if timestamp_unit is not None else default_unit
    time = _elapsed_time(path, raw[time_field], unit)
    # 时间戳重复时，使用最后写入的命令和反馈。
    keep = np.r_[np.diff(time) > 0.0, True]
    if not keep.all():
        warnings.warn(f"{path}: kept the last row at each of {np.count_nonzero(~keep)} repeated timestamps")
        time, raw = time[keep], raw[keep]
    if len(time) < 3:
        raise ValueError(f"{path}: at least three distinct timestamps are required")

    dt = np.diff(time)
    if max_gap_s is not None and dt.max() > max_gap_s:
        raise ValueError(f"{path}: sample gap of {dt.max():.6g} s exceeds {max_gap_s:g} s, split the recording at the gap")
    substeps = np.maximum(1, np.ceil(dt / physics_dt - 1e-9).astype(int))
    feedback_torque = raw[feedback_field] if feedback_field in names else None
    if initial_torque is None:
        initial_torque = float(feedback_torque[0]) if feedback_torque is not None else 0.0
    if not math.isfinite(initial_torque):
        raise ValueError(f"{path}: initial_torque must be finite")
    if not math.isfinite(load_inertia) or load_inertia < 0.0:
        raise ValueError(f"{path}: load_inertia must be finite and nonnegative")

    return {
        "name": path.stem,
        "time": time,
        "ref_torque": raw["tau_ref" if is_firmware_log else "ref_torque"],
        "position": raw["q_fdb" if is_firmware_log else "position"],
        "velocity": raw["dq_fdb" if is_firmware_log else "velocity"],
        "feedback_torque": feedback_torque,
        "initial_torque": initial_torque,
        "load_inertia": load_inertia,
        "substeps": substeps,
        "substep_dt": dt / substeps,
    }


def normalize_motor(motor):
    # 旧 YAML 中 velocity_limit 用 rad/s，saturation_effort 用 N·m。
    motor = motor.copy()
    if "no_load_speed_rpm" not in motor and "velocity_limit" in motor:
        motor["no_load_speed_rpm"] = motor["velocity_limit"] * (60.0 / math.tau)
    if "stall_torque_nm" not in motor and "saturation_effort" in motor:
        motor["stall_torque_nm"] = motor["saturation_effort"]
    motor.setdefault("torque_scale", 1.0)
    fields = ("effort_limit", "stall_torque_nm", "no_load_speed_rpm", "torque_scale")
    for field in fields:
        value = motor.get(field)
        if value is None or not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"motor.{field} must be finite and positive")
    return {field: float(motor[field]) for field in fields}


def dc_motor_clip(ref_torque, velocity, effort_limit, stall_torque, no_load_speed, torque_scale):
    # 两个边界均受电流上限约束，超速区的目标力矩可以落在制动象限。
    back_emf_torque = stall_torque * (velocity / no_load_speed)
    lower = max(-effort_limit, min(effort_limit, -stall_torque - back_emf_torque))
    upper = max(-effort_limit, min(effort_limit, stall_torque - back_emf_torque))
    return min(upper, max(lower, torque_scale * ref_torque))


def first_order_step(torque_prev, torque_target, time_constant, dt):
    if time_constant <= 0.0:
        return torque_target, torque_target
    alpha = -math.expm1(-dt / time_constant)
    torque_next = torque_prev + alpha * (torque_target - torque_prev)
    # 用该物理步的平均力矩积分机械状态，步末力矩用于和遥测比较。
    torque_avg = torque_target + (torque_prev - torque_target) * (time_constant / dt) * alpha
    return torque_next, torque_avg


class MotorSimulator:
    def __init__(self, motor, physics_dt):
        self.motor = normalize_motor(motor)
        self.physics_dt = physics_dt
        self.no_load_speed = self.motor["no_load_speed_rpm"] * (math.tau / 60.0)
        self.model = mujoco.MjModel.from_xml_string(MJCF)
        self.data = mujoco.MjData(self.model)

    def simulate(self, params, dataset):
        armature, damping, friction, time_constant = params[:4]
        torque_scale = params[4] if len(params) > 4 else self.motor["torque_scale"]
        total_inertia = armature + dataset["load_inertia"]
        model, data = self.model, self.data
        model.dof_armature[0] = total_inertia - BODY_INERTIA
        model.dof_damping[0] = damping
        model.dof_frictionloss[0] = friction
        model.opt.timestep = self.physics_dt
        mujoco.mj_setConst(model, data)
        mujoco.mj_resetData(model, data)
        data.qpos[0] = dataset["position"][0]
        data.qvel[0] = dataset["velocity"][0]
        mujoco.mj_forward(model, data)

        n_samples = len(dataset["time"])
        position, velocity, torque, target = np.empty((4, n_samples))
        position[0], velocity[0] = data.qpos[0], data.qvel[0]
        torque_state = torque[0] = dataset["initial_torque"]
        tau_ref = dataset["ref_torque"]
        limits = self.motor["effort_limit"], self.motor["stall_torque_nm"], self.no_load_speed, torque_scale

        for k, (steps, dt) in enumerate(zip(dataset["substeps"], dataset["substep_dt"], strict=True)):
            model.opt.timestep = dt
            torque_command = tau_ref[k]
            # 目标扭矩保持到下一采样点，每个物理步用当前转速更新限幅。
            for substep in range(int(steps)):
                tau_target = dc_motor_clip(torque_command, data.qvel[0], *limits)
                if substep == 0:
                    target[k] = tau_target
                torque_state, torque_avg = first_order_step(torque_state, tau_target, time_constant, dt)
                data.ctrl[0] = torque_avg
                mujoco.mj_step(model, data)

            position[k + 1], velocity[k + 1], torque[k + 1] = data.qpos[0], data.qvel[0], torque_state
            if not math.isfinite(data.qpos[0]) or not math.isfinite(data.qvel[0]) or abs(data.qvel[0]) > 1e5:
                return None

        target[-1] = dc_motor_clip(tau_ref[-1], velocity[-1], *limits)
        if not math.isclose(data.time, dataset["time"][-1], rel_tol=1e-7, abs_tol=1e-7):
            return None
        return {"position": position, "velocity": velocity, "torque": torque, "target_torque": target}


class ParameterSpace(FitParameters):
    def __init__(self, bounds, ideal=False):
        names = PARAM_NAMES[:3] if ideal else PARAM_NAMES
        if "torque_scale" in bounds:
            names += ("torque_scale",)
        super().__init__(names, bounds, log_scaled=("armature", "time_constant"))
        if self.minimum[0] <= BODY_INERTIA:
            raise ValueError("armature must be larger than the dummy body inertia")
        self.ideal = ideal

    def decode(self, x):
        params = super().decode(x)
        return np.insert(params, 3, 0.0, axis=-1) if self.ideal else params


def compute_loss(prediction, dataset, weights, scales):
    loss = 0.0
    for signal in LOG_SIGNALS:
        if weights[signal] == 0.0:
            continue
        key = "feedback_torque" if signal == "torque" else signal
        measured = dataset[key]
        if measured is None:
            raise ValueError(f"{dataset['name']}: torque loss needs feedback torque data")
        residual = (prediction[signal][1:] - measured[1:]) / scales[signal]
        loss += weights[signal] * np.mean(residual**2)
    return float(loss)


# 每个进程使用自己的 MuJoCo model 和 data。
_WORKER = {}


def init_worker(config, ideal, datasets):
    _WORKER.update(
        datasets=datasets,
        simulator=MotorSimulator(config["motor"], config["simulation"]["physics_dt"]),
        space=ParameterSpace(config["bounds"], ideal=ideal),
        weights=config["loss"]["weights"],
        scales=config["loss"]["scales"],
    )


def objective(x):
    params = _WORKER["space"].decode(x)
    losses = []
    for dataset in _WORKER["datasets"]:
        prediction = _WORKER["simulator"].simulate(params, dataset)
        if prediction is None:
            return BAD_LOSS
        loss = compute_loss(prediction, dataset, _WORKER["weights"], _WORKER["scales"])
        if not math.isfinite(loss):
            return BAD_LOSS
        losses.append(loss)
    # 每条试验的损失独立平均，较长的日志不会获得更多权重。
    return float(np.mean(losses))


def make_gpu_scorer(config, space, datasets):
    import torch

    device = torch.device(config["optimizer"]["device"])
    if not torch.cuda.is_available() or (device.index is not None and device.index >= torch.cuda.device_count()):
        raise ValueError(f"CUDA device {device} is unavailable, use --device cpu to run on MuJoCo CPU")
    try:
        from tools.sysid.single_motor.batched_motor import BatchedMotorObjective
    except ImportError as exc:
        raise ValueError("CUDA batch simulation requires the Triton package provided by the Linux CUDA PyTorch installation") from exc

    simulator = MotorSimulator(config["motor"], config["simulation"]["physics_dt"])
    score_batch = BatchedMotorObjective(simulator, datasets, config["loss"]["weights"], config["loss"]["scales"], device)

    def score_population(candidates):
        losses = score_batch(space.decode(candidates))
        return np.where(np.isfinite(losses), losses, BAD_LOSS).tolist()

    return score_population


def optimize(config, ideal, output_dir, datasets):
    settings = config["optimizer"]
    space = ParameterSpace(config["bounds"], ideal=ideal)
    dimension = space.dimension
    method = optimizer_method(settings["method"], dimension)
    names = (*PARAM_NAMES, "torque_scale") if "torque_scale" in space.names else PARAM_NAMES
    history = []
    workers = settings["workers"]
    use_cuda = settings.get("device", "cpu") != "cpu"
    pool = nullcontext()
    if use_cuda:
        gpu_score_population = make_gpu_scorer(config, space, datasets)
    else:
        initargs = (config, ideal, datasets)
        if workers > 1:
            pool = ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=initargs)
        else:
            init_worker(*initargs)
    print(f"[optimizer] {method} on {settings.get('device', 'cpu')}, population={settings['population_size']}", flush=True)

    with pool as executor, (output_dir / "loss_history.csv").open("w", encoding="utf-8", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(("generation", "best_loss", "mean_loss", *names))
        map_fn = executor.map if executor is not None else map

        def record(x, loss, population_losses):
            row = [len(history) + 1, loss, float(np.mean(population_losses)), *space.decode(x)]
            history.append(row)
            writer.writerow(row)
            log.flush()
            if row[0] == 1 or row[0] % 10 == 0:
                print(f"[fit] generation {row[0]}  loss={loss:.6g}", flush=True)

        def score_population(candidates):
            return gpu_score_population(candidates) if use_cuda else list(map_fn(objective, candidates))

        best_x, best_loss = run_population(settings, dimension, score_population, record)

    if best_x is None or not math.isfinite(best_loss) or best_loss >= BAD_LOSS:
        raise ValueError("optimization did not find a valid simulation")
    return space.decode(best_x), float(best_loss), np.asarray(history)


def evaluate(config, params, output_dir, datasets):
    from matplotlib.figure import Figure

    simulator = MotorSimulator(config["motor"], config["simulation"]["physics_dt"])
    metrics = {}

    for split, experiments in datasets.items():
        for i, dataset in enumerate(experiments):
            name = f"{split}_{i}_{dataset['name']}"
            prediction = simulator.simulate(params, dataset)
            if prediction is None:
                raise ValueError(f"{name}: evaluation failed")
            time = dataset["time"]
            observed = {key: dataset[key] for key in ("position", "velocity")}
            if dataset["feedback_torque"] is not None:
                observed["torque"] = dataset["feedback_torque"]
            metrics[name] = {
                f"{key}_rmse": float(np.sqrt(np.mean((prediction[key][1:] - values[1:]) ** 2)))
                for key, values in observed.items()
            }
            metrics[name]["samples"] = len(time)

            figure = Figure(figsize=(12, 8), layout="constrained")
            axes = figure.subplots(3, 1, sharex=True)
            labels = ("Position [rad]", "Velocity [rad/s]", "Torque [N·m]")
            for ax, key, label in zip(axes, LOG_SIGNALS, labels, strict=True):
                ax.plot(time, prediction[key], label="Simulation")
                if key in observed:
                    ax.plot(time, observed[key], label="Measured", alpha=0.75)
                if key == "torque":
                    ax.plot(time, dataset["ref_torque"], label="Reference torque", alpha=0.6)
                    ax.plot(time, prediction["target_torque"], label="Limited torque target", linestyle="--", alpha=0.7)
                ax.set_ylabel(label)
                ax.legend()
                ax.grid(alpha=0.3)
            axes[-1].set_xlabel("Time [s]")
            figure.suptitle(name)
            figure.savefig(output_dir / f"{name}.png", dpi=140)

            columns = {
                "time_s": time, "tau_ref": dataset["ref_torque"],
                "q_fdb": observed["position"], "q_sim": prediction["position"],
                "dq_fdb": observed["velocity"], "dq_sim": prediction["velocity"],
                "tau_target": prediction["target_torque"], "tau_sim": prediction["torque"],
            }
            if "torque" in observed:
                columns["tau_fdb"] = observed["torque"]
            np.savetxt(
                output_dir / f"{name}.csv", np.column_stack(tuple(columns.values())), delimiter=",",
                header=",".join(columns), comments="",
            )
            print(f"[{name}] {metrics[name]}")
    return metrics


def load_config(path, ideal=False, device=None, *, torque_response=False, config=None):
    if config is None:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("configuration must be a YAML mapping")
    fit = config.get("fit", {})
    if not isinstance(fit, dict):
        raise ValueError("fit must be a YAML mapping")
    mode = "torque_response" if torque_response else "ideal" if ideal else fit.get("mode", "dynamics")
    if mode not in ("dynamics", "ideal", "torque_response"):
        raise ValueError("fit.mode must be dynamics, ideal, or torque_response")
    config["fit_mode"] = mode
    config["motor"] = normalize_motor(config["motor"])
    simulation = config["simulation"]
    max_gap = simulation.get("max_gap_s", 0.1)
    if not math.isfinite(simulation["physics_dt"]) or simulation["physics_dt"] <= 0:
        raise ValueError("simulation.physics_dt must be finite and positive")
    if max_gap is not None and (not math.isfinite(max_gap) or max_gap <= 0):
        raise ValueError("simulation.max_gap_s must be finite and positive or null")
    if mode == "torque_response":
        profile = {**config.get("torque_response", {}), **fit.get("torque_response", {})}
        config["torque_response"] = profile
        config["optimizer"] = configure_optimizer(profile.get("optimizer", {}), torque_response=True, device=device)
        return config, load_datasets(path, config)

    profile = fit.get("dynamics", {})
    if "parameters" in profile:
        config["bounds"] = profile["parameters"]
        unknown = set(config["bounds"]) - {*PARAM_NAMES, "torque_scale"}
        if unknown:
            raise ValueError(f"unknown dynamic parameters: {', '.join(sorted(map(str, unknown)))}")
    settings = configure_optimizer(profile.get("optimizer", config.get("optimizer", {})), device=device)
    config["optimizer"] = settings
    weights, scales = config["loss"]["weights"], config["loss"]["scales"]
    for name in LOG_SIGNALS:
        if not math.isfinite(weights[name]) or weights[name] < 0.0 or not math.isfinite(scales[name]) or scales[name] <= 0.0:
            raise ValueError(f"loss.{name} requires a finite nonnegative weight and a finite positive scale")
    if not any(weights[name] for name in LOG_SIGNALS):
        raise ValueError("at least one loss weight must be positive")
    space = ParameterSpace(config["bounds"], ideal=mode == "ideal")
    if "torque_scale" in space.free_names and weights["torque"] == 0.0:
        raise ValueError("fitting torque_scale requires positive torque loss weight")
    settings["method"] = optimizer_method(settings["method"], space.dimension)
    if space.dimension == 0:
        settings["device"] = "cpu"
    config["fitted_parameters"] = list(space.free_names)
    return config, load_datasets(path, config, require_training_torque=weights["torque"] > 0.0)


def load_datasets(path, config, *, require_training_torque=False):
    simulation = config["simulation"]
    max_gap = simulation.get("max_gap_s", 0.1)
    datasets = {}
    for split in ("train", "validation"):
        datasets[split] = []
        for experiment in config["datasets"].get(split, []):
            filename = Path(experiment["file"]).expanduser()
            candidate = path.parent / filename
            if candidate.exists():
                filename = candidate
            elif not filename.exists():
                filename = PROJECT_ROOT / filename
            dataset = load_dataset(
                filename, experiment["load_inertia"], simulation["physics_dt"], max_gap_s=max_gap,
                timestamp_unit=experiment.get("timestamp_unit"), initial_torque=experiment.get("initial_torque"),
            )
            if split == "train" and require_training_torque and dataset["feedback_torque"] is None:
                raise ValueError(f"{filename}: loss.weights.torque is positive but feedback torque is missing")
            median_dt = np.median(np.diff(dataset["time"]))
            print(f"[{split}] {filename}: {len(dataset['time'])} samples, {1 / median_dt:.1f} Hz (median), "
                  f"load={dataset['load_inertia']:g} kg·m²")
            datasets[split].append(dataset)
    if not datasets["train"]:
        raise ValueError("at least one training dataset is required")
    return datasets


def write_fit_results(output_dir, result, metrics):
    for filename, data in (("identified_params.yaml", result), ("metrics.yaml", metrics)):
        with (output_dir / filename).open("w", encoding="utf-8") as stream:
            yaml.safe_dump(data, stream, sort_keys=False)
    print(yaml.safe_dump(result, sort_keys=False))


def run(config, datasets, *, output=None, fit_until_s=None):
    fit_mode = config["fit_mode"]
    if fit_until_s is not None and fit_mode != "torque_response":
        raise ValueError("fit_until_s 仅用于 torque_response 模式")
    out = output if output is not None else RESULTS_DIR / "single_motor"
    if output is None and fit_mode == "torque_response":
        out /= "torque_response"
    out.mkdir(parents=True, exist_ok=True)
    if fit_mode == "torque_response":
        from tools.sysid.single_motor.torque_response import fit_and_report

        result, metrics = fit_and_report(config, datasets, out, fit_until_s=fit_until_s)
        write_fit_results(out, result, metrics)
        print(f"[done] {out}")
        return

    params, loss, history = optimize(config, fit_mode == "ideal", out, datasets["train"])
    metrics = evaluate(config, params, out, datasets)
    motor = config["motor"].copy()
    if len(params) > 4:
        motor["torque_scale"] = float(params[4])
    result = {
        "motor_model": "IdealDCMotor" if params[3] == 0.0 else "FirstOrderDCMotor",
        "mechanical": dict(zip(PARAM_NAMES[:3], map(float, params[:3]), strict=True)),
        "actuator": {"time_constant": float(params[3]), "torque_scale": motor["torque_scale"]},
        "torque_speed_limit": {key: motor[key] for key in ("effort_limit", "stall_torque_nm", "no_load_speed_rpm")},
        "optimizer": config["optimizer"]["method"],
        "fitted_parameters": config["fitted_parameters"],
        "device": config["optimizer"]["device"],
        "best_loss": loss,
    }
    write_fit_results(out, result, metrics)

    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 4), layout="constrained")
    ax = figure.subplots()
    ax.semilogy(history[:, 0], np.maximum(history[:, 1:3], 1e-30), label=("Best loss", "Mean loss"))
    ax.set(xlabel="Generation", ylabel="Loss")
    ax.legend()
    ax.grid(alpha=0.3)
    figure.savefig(out / "loss_curve.png", dpi=140)
    print(f"[done] {out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"), help="单电机辨识 YAML 配置")
    parser.add_argument("--output", type=Path, help="输出目录")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ideal", action="store_true", help="关闭一阶力矩响应，用于对照")
    mode.add_argument("--torque-response", action="store_true", help="用实测转速和力矩拟合增益、一阶响应及等效延迟")
    parser.add_argument("--fit-until-s", type=float, help="力矩响应模式下只拟合此时刻以前的样本，其余用于验证")
    parser.add_argument("--device", help="覆盖 optimizer.device，可用 cpu、cuda 或 cuda:N")
    args = parser.parse_args(argv)

    try:
        config, datasets = load_config(args.config, args.ideal, args.device, torque_response=args.torque_response)
        output = args.output
        if output is None and "output" in config:
            output = PROJECT_ROOT / config["output"]
        run(config, datasets, output=output, fit_until_s=args.fit_until_s)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        parser.exit(1, f"辨识失败：{exc}\n")


if __name__ == "__main__":
    main()
