"""用实测转速和力矩日志拟合一阶力矩响应及等效延迟。"""

import numpy as np
from scipy.optimize import least_squares

from tools.sysid.single_motor.optimization import FitParameters, optimizer_method, run_population


PARAMETERS = ("time_constant", "torque_scale", "delay_s")
DEFAULT_BOUNDS = {
    "time_constant": (0.0001, 0.2),
    "torque_scale": (0.1, 3.0),
    "delay_s": (0.0, 0.05),
}


def predict(time, ref, initial_torque, limits, params):
    time_constant, gain, delay = params
    delayed_ref = np.interp(time - delay, time, ref)
    command = gain * delayed_ref
    target = np.clip(command, *limits)
    dt = np.diff(time)
    alpha = -np.expm1(-dt / time_constant) if time_constant > 0.0 else np.ones_like(dt)
    torque = np.empty_like(time)
    torque[0] = initial_torque
    for i, fraction in enumerate(alpha):
        torque[i + 1] = torque[i] + fraction * (target[i] - torque[i])
    return target, torque, target != command


def fit_and_report(config, datasets, output_dir, *, fit_until_s=None):
    options = config.get("torque_response", {})
    cutoff = fit_until_s if fit_until_s is not None else options.get("fit_until_s")
    if cutoff is not None and (not np.isfinite(cutoff) or cutoff <= 0):
        raise ValueError("torque_response.fit_until_s must be finite and positive")
    parameters = options["parameters"] if "parameters" in options else DEFAULT_BOUNDS | options.get("bounds", {})
    unknown = set(parameters) - set(PARAMETERS)
    if unknown:
        raise ValueError(f"unknown torque response parameters: {', '.join(sorted(map(str, unknown)))}")
    space = FitParameters(PARAMETERS, parameters, log_scaled=("time_constant",))
    settings = config["optimizer"]
    method = optimizer_method(settings["method"], space.dimension)

    motor = config["motor"]
    stall_torque = motor["stall_torque_nm"]
    effort_limit = motor["effort_limit"]
    no_load_speed = motor["no_load_speed_rpm"] * (2.0 * np.pi / 60.0)
    runs = {}
    for split, experiments in datasets.items():
        for index, dataset in enumerate(experiments):
            name = f"{split}_{index}_{dataset['name']}"
            if dataset["feedback_torque"] is None:
                raise ValueError(f"{name}: torque response requires feedback torque data")
            time = dataset["time"]
            fit_end = len(time) if split == "train" else 0
            if fit_end and cutoff is not None:
                fit_end = int(np.searchsorted(time, cutoff))
                if not 1 < fit_end < len(time):
                    raise ValueError(f"{name}: fit_until_s must leave samples for both fitting and validation")
            # 用实测转速计算四象限限幅，力矩拟合独立于机械模型的积分轨迹。
            back_emf = stall_torque * (dataset["velocity"] / no_load_speed)
            limits = np.clip(np.array([-stall_torque, stall_torque])[:, None] - back_emf, -effort_limit, effort_limit)
            runs[name] = (dataset, fit_end, limits)

    training = [(dataset, end, limits) for dataset, end, limits in runs.values() if end]
    # 每条记录的首帧用于初始化。
    if sum(end - 1 for _, end, _ in training) < space.dimension:
        raise ValueError("torque response needs at least one training residual per fitted parameter")
    if "delay_s" in space.free_names and not any(np.ptp(dataset["ref_torque"][:end]) > 0 for dataset, end, _ in training):
        raise ValueError("fitting delay_s requires training samples with varying reference torque")

    def residual(coordinates):
        params = space.decode(coordinates)
        errors = []
        for dataset, end, limits in training:
            _, torque, _ = predict(
                dataset["time"][:end], dataset["ref_torque"][:end], dataset["initial_torque"], limits[:, :end], params,
            )
            errors.append(torque[1:] - dataset["feedback_torque"][1:end])
        return np.concatenate(errors)

    print(f"[optimizer] {method} on cpu", flush=True)
    if method == "least_squares":
        initial = space.encode([0.02, motor["torque_scale"], 0.0])
        starts = [initial]
        if "delay_s" in space.free_names and settings["delay_starts"] > 1:
            # 延迟改变插值区间，从多个初始延迟搜索。
            starts = np.tile(initial, (settings["delay_starts"], 1))
            starts[:, space.free_names.index("delay_s")] = np.linspace(-1.0, 1.0, len(starts))
        fits = (
            least_squares(residual, start, bounds=(-1.0, 1.0), max_nfev=settings["max_nfev"])
            for start in starts
        )
        best = min((fit for fit in fits if fit.success), key=lambda fit: fit.cost, default=None)
        if best is None:
            raise ValueError("torque response least squares did not converge")
        coordinates, loss = best.x, float(np.mean(best.fun**2))
    else:
        def score_population(candidates):
            return [float(np.mean(residual(candidate)**2)) for candidate in candidates]

        coordinates, loss = run_population(settings, space.dimension, score_population)
    if coordinates is None or not np.isfinite(loss):
        raise ValueError("torque response optimizer did not find a valid fit")
    params = space.decode(coordinates)

    metrics = {
        name: report_response(output_dir, name, dataset, end, limits, params)
        for name, (dataset, end, limits) in runs.items()
    }
    result = {
        "motor_model": "FirstOrderTorqueResponse",
        "actuator": dict(zip(PARAMETERS, map(float, params), strict=True)),
        "optimizer": method,
        "fitted_parameters": list(space.free_names),
        "device": "cpu",
        "best_loss": float(loss),
    }
    return result, metrics


def report_response(output_dir, name, dataset, fit_end, limits, params):
    from matplotlib.figure import Figure

    time = dataset["time"]
    ref = dataset["ref_torque"]
    feedback = dataset["feedback_torque"]
    target, prediction, clipped = predict(time, ref, dataset["initial_torque"], limits, params)
    error = prediction - feedback
    metrics = {
        "samples": len(time),
        "torque_rmse": float(np.sqrt(np.mean(error[1:] ** 2))),
        "clipped_samples": int(clipped.sum()),
    }
    if fit_end > 1:
        metrics.update(fit_samples=fit_end - 1, fit_torque_rmse=float(np.sqrt(np.mean(error[1:fit_end] ** 2))))
    if fit_end < len(time):
        holdout_start = max(1, fit_end)
        metrics.update(
            validation_samples=len(time) - holdout_start,
            validation_torque_rmse=float(np.sqrt(np.mean(error[holdout_start:] ** 2))),
        )

    figure = Figure(figsize=(12, 5), layout="constrained")
    ax = figure.subplots()
    ax.plot(time, ref, label="Reference torque", alpha=0.45)
    ax.plot(time, feedback, label="Measured torque")
    ax.plot(time, prediction, label="Predicted torque")
    if 0 < fit_end < len(time):
        ax.axvspan(time[fit_end], time[-1], alpha=0.12, label="Validation")
    ax.set(xlabel="Time [s]", ylabel="Torque [N·m]", title=name)
    ax.legend()
    figure.savefig(output_dir / f"{name}.png", dpi=140)

    used_for_fit = (np.arange(len(time)) > 0) & (np.arange(len(time)) < fit_end)
    np.savetxt(
        output_dir / f"{name}.csv", np.column_stack((time, ref, target, prediction, feedback, used_for_fit)),
        fmt=("%.18e",) * 5 + ("%d",), delimiter=",", comments="",
        header="time_s,tau_ref,tau_target,tau_sim,tau_fdb,used_for_fit",
    )
    print(f"[{name}] {metrics}")
    return metrics
