"""导出系统辨识使用的实测观测量及拟合前后的仿真曲线。"""

from pathlib import Path


def save_fit_curves(out, sequences, residual_fn, initial_params, fitted_params):
    from mujoco import sysid

    _, initial, _ = residual_fn(initial_params.as_nominal_vector(), initial_params, return_pred_all=True)
    _, fitted, measured = residual_fn(fitted_params.as_vector(), fitted_params, return_pred_all=True)

    units = {sysid.SignalType.MjStateQPos: "rad", sysid.SignalType.MjStateQVel: "rad/s"}
    plots = []
    units_by_signal = {}
    for name, (observed,), (before,), (after,) in zip(sequences.sequence_name, measured, initial, fitted, strict=True):
        signals = tuple(observed.signal_mapping)
        units_by_signal.update({signal: units[kind] for signal, (kind, _) in observed.signal_mapping.items()})
        traces = []
        for series in (observed, before, after):
            columns = [series.get_indices(signal)[1][0] for signal in signals]
            traces.append((series.times, series.data[:, columns]))
        plots.append((name, signals, traces))
    save_trajectory_curves(out, sequences.name, plots, units_by_signal)


def save_trajectory_curves(out, model_name, trajectories, units_by_signal, *, filename_prefix="fit_curves", fitted_only=False,
                           measured_label="Measured (fit input)"):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    styles = (
        (measured_label, "#20252b", "-"),
        ("Before fitting", "#d55e00", ":"),
        ("After fitting", "#0072b2", "--"),
    )
    if fitted_only:
        styles = (("Measured", "#20252b", "-"), styles[-1])
    paths = []
    for index, (name, signals, traces) in enumerate(trajectories, start=1):
        figure = Figure(figsize=(10, 2.5 * len(signals)), dpi=140, layout="constrained")
        axes = figure.subplots(len(signals), sharex=True, squeeze=False)[:, 0]
        figure.suptitle(f"{model_name} / {name}", parse_math=False)
        for column, (axis, signal) in enumerate(zip(axes, signals, strict=True)):
            for (times, values), (label, color, linestyle) in zip(traces, styles, strict=True):
                axis.plot(times, values[:, column], label=label, color=color, linestyle=linestyle)
            axis.set_title(signal, loc="left", parse_math=False)
            axis.set_ylabel(units_by_signal[signal])
            axis.grid(alpha=0.25)
        axes[0].legend(ncols=len(styles))
        axes[-1].set_xlabel("Time (s)")

        path = out / f"{filename_prefix}_{index:02d}_{Path(name).name}.png"
        FigureCanvasAgg(figure).print_png(path)
        print(f"[plot] {path}", flush=True)
        paths.append(path)
    return paths
