"""在同一个窗口查看左腿、右腿或双轮日志的 MuJoCo 仿真画面和回放曲线。"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, replace
from pathlib import Path
import sys

import mujoco
from mujoco import sysid
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.sysid.fitted_params import load_params
from tools.sysid.gas_spring import enable_gas_springs
from tools.sysid.legs import sysid_leg
from tools.sysid.wheels import sysid_wheels


TARGETS = tuple(f"{side}_leg" for side in sysid_leg.CONFIGS) + ("wheels",)
STATE = mujoco.mjtState.mjSTATE_FULLPHYSICS


@dataclass(frozen=True)
class ReplayResult:
    path: Path
    start: float
    end: float
    states: np.ndarray
    measured_times: np.ndarray
    measured: np.ndarray
    simulated: np.ndarray
    reference_times: np.ndarray
    references: np.ndarray
    signals: tuple[str, ...]
    params: np.ndarray

    @property
    def times(self):
        return self.states[:, 0]

    @property
    def rmse(self):
        return np.sqrt(np.mean((self.simulated - self.measured)**2, axis=0))


class Replay:
    def __init__(self, target, *, model_path=None, sample_rate_hz=None, params_path=None):
        self.is_wheels = target == "wheels"
        cfg = sysid_wheels.CFG if self.is_wheels else sysid_leg.CONFIGS[target.removesuffix("_leg")]
        if model_path is not None:
            cfg = replace(cfg, model=model_path)
        if sample_rate_hz is not None:
            if not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
                raise ValueError("sample_rate_hz 必须为有限正数")
            cfg = replace(cfg, sample_rate_hz=sample_rate_hz)

        if self.is_wheels:
            self.spec = sysid_wheels.load_wheel_spec(cfg)
            actuators = sysid_wheels.WHEEL_ACTUATORS
        else:
            self.spec = sysid_leg.load_spec(cfg)
            actuators = cfg.active_actuators
        self.cfg = cfg
        self.model = self.spec.compile()
        self.motors = [self.model.actuator(name).id for name in actuators.values()]

        default_path = cfg.out / "identified_params.npz"
        self.params_path = default_path if params_path is None and default_path.is_file() else params_path
        self.params = load_params(cfg, self.params_path)

    def run(self, path: Path, start=0.0, end=None, values=None) -> ReplayResult:
        if self.is_wheels:
            control, measured, initial = sysid_wheels.load_log(path, self.model, self.cfg)
        else:
            control, measured, initial = sysid_leg.load_sequence(path, self.model, self.cfg)

        duration = float(measured.times[-1])
        end = duration if end is None else end
        if duration < end <= duration + 1e-9:
            end = duration
        if not 0 <= start < end <= duration:
            raise ValueError(f"{path}: 回放区间须位于 0 到 {duration:g} s 内，且结束时间大于开始时间")

        params = self.params.copy()
        if values is not None:
            values = np.asarray(values, dtype=float)
            if values.shape != (params.size,) or not np.isfinite(values).all() or (values < 0).any():
                raise ValueError("辨识参数须为有限非负数")
            params.update_from_vector(values)
        model = enable_gas_springs(sysid.apply_param_modifiers(params, self.spec.copy()))
        inputs = control.resample(target_dt=model.opt.timestep)
        trajectory, = sysid.sysid_rollout(model, mujoco.MjData(model), inputs, initial)
        state = trajectory.state
        # SysID 用最后一帧作观测终点，实际施加的控制比采样点少一帧。
        expected = initial[0] + model.opt.timestep * np.arange(1, len(trajectory.control.times) + 1)
        if state.times.shape != expected.shape or not np.isfinite(state.data).all() or not np.allclose(
            state.times, expected, rtol=0, atol=1e-8,
        ):
            raise RuntimeError(f"{path}: MuJoCo 回放提前停止或出现非有限状态")

        # 拟合从第一步仿真输出开始比较，在实测时间点插值仿真结果。
        samples = (measured.times >= max(start, state.times[0]) - 1e-9) & (measured.times <= min(end, state.times[-1]) + 1e-9)
        times = measured.times[samples]
        if not times.size:
            raise ValueError(f"{path}: 所选区间内没有可比较的实测帧")
        signals = tuple(measured.signal_mapping)
        indices = [1 + state.get_indices(signal)[1][0] for signal in signals]
        simulated = np.column_stack([np.interp(times, state.times, state.data[:, i]) for i in indices])
        frames = np.vstack((initial, state.data))
        # 区间起点介于两步之间时，用该时刻之前最近的姿态作为首帧。
        first = np.searchsorted(frames[:, 0], start + 1e-9, side="right") - 1
        last = np.searchsorted(frames[:, 0], end + 1e-9, side="right")
        references = control.data[:, self.motors] / self.model.actuator_gear[self.motors, 0]
        return ReplayResult(
            path, start, end, frames[first:last], times, measured.data[samples], simulated,
            control.times, references, signals, params.as_vector(),
        )


def find_logs(directory: Path, target: str) -> list[Path]:
    columns = {"ref_dq_left", "ref_dq_right"} if target == "wheels" else {"ref_q_front", "ref_q_rear"}
    paths = []
    for path in sorted(directory.glob(f"{target}*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            if columns.issubset(next(csv.reader(stream), ())):
                paths.append(path.resolve())
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=TARGETS, default="left_leg", help="回放对象，默认 left_leg")
    parser.add_argument("--log", type=Path, help="回放 CSV，缺省时选择目录中匹配对象的首份参考值日志")
    parser.add_argument("--log-dir", type=Path, default=Path("logs/sysid"), help="可切换日志的目录")
    parser.add_argument("--start", type=float, default=0.0, help="显示区间起始时间，相对于 CSV 首帧，单位 s")
    parser.add_argument("--end", type=float, help="显示区间结束时间，相对于 CSV 首帧，单位 s")
    parser.add_argument("--model", type=Path, help="单腿或双轮 MJCF，默认与离线辨识一致")
    parser.add_argument("--sample-rate-hz", type=float, help="CSV 采样频率，默认与离线辨识一致")
    parser.add_argument("--params", type=Path, help="辨识结果 NPZ，默认自动查找当前对象的结果")
    parser.add_argument("--no-vis", action="store_true", help="无窗口回放并打印 RMSE")
    args = parser.parse_args(argv)

    try:
        paths = find_logs(args.log_dir, args.target) if args.log is None or not args.no_vis else []
        if args.log is not None:
            path = args.log.resolve()
            if path not in paths:
                paths.insert(0, path)
        elif paths:
            path = paths[0]
        else:
            parser.error(f"{args.log_dir} 下没有 {args.target} 的参考值日志，请用 --log 指定 CSV")
        replay = Replay(args.target, model_path=args.model,
                        sample_rate_hz=args.sample_rate_hz, params_path=args.params)
        result = replay.run(path, args.start, args.end)
        print(f"[params] {replay.params_path or '辨识脚本配置的初始参数'}")
        print(f"[replay] {path.name} [{result.start:.3f}, {result.end:.3f}] s，{len(result.measured_times)} 个比较点")
        for name, value in zip(result.signals, result.rmse, strict=True):
            unit = "rad" if name.endswith("_qpos") else "rad/s"
            print(f"  {name} RMSE {value:.6g} {unit}")
        if not args.no_vis:
            from tools.sysid.replay_panel import show_replay

            show_replay(replay, paths, result)
    except KeyboardInterrupt:
        return
    except (OSError, ValueError, RuntimeError, mujoco.FatalError) as exc:
        parser.exit(1, f"SysID replay: {exc}\n")


if __name__ == "__main__":
    main()
