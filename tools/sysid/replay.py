"""在 Genesis 回放左腿 SysID 日志并交互调整模型参数。"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import math
from pathlib import Path
from queue import Empty, SimpleQueue
import time

import numpy as np

from assets.robot.gas_spring import GAS_SPRING_STROKE_AT_ZERO_POSITION
from src.genesis.utils.gas_spring import gas_spring_extension_signs, gas_spring_force


@dataclass(frozen=True)
class Parameters:
    joints: tuple[tuple[float, ...], ...]  # 依次为每个关节的摩擦、阻尼、armature。
    spring: tuple[float, ...]
    offsets: tuple[float, float]

    def validate(self):
        mechanical = (*np.ravel(self.joints), *self.spring)
        if any(not math.isfinite(value) or value < 0 for value in mechanical):
            raise ValueError("Joint and spring parameters must be finite and nonnegative.")
        if not all(map(math.isfinite, self.offsets)):
            raise ValueError("Encoder offsets must be finite.")


JOINT_FIELDS = ("frictionloss", "damping", "armature")
SPRING_FIELDS = ("preload_force", "stiffness", "quadratic_stiffness", "damping", "max_compression", "stroke_at_zero_position")


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    recorded_times: np.ndarray
    recorded: np.ndarray
    times: np.ndarray
    measured: np.ndarray
    controls: np.ndarray
    initial_state: np.ndarray


@dataclass(frozen=True)
class Snapshot:
    path: Path
    duration: float
    segment: Segment
    history: np.ndarray
    index: int
    playing: bool
    message: str
    rmse: tuple[float, ...]


class Replay:
    def __init__(self, gs, *, show_viewer, model_path=None, initial_state=None):
        from .left_leg import sysid_left_leg as left
        from src.genesis.config import get_env_cfg

        self.left = left
        cfg = replace(
            left.CFG, model=model_path or left.CFG.model, initial_state=initial_state or left.CFG.initial_state,
            timestamp_grid_tolerance_s=None,
        )
        self.cfg = cfg
        self.model = left.load_spec(cfg.model, wheel_input=True).compile()
        self.dt = 1.0 / cfg.sample_rate_hz
        self.reference = left.make_initial_state(self.model, cfg.initial_state, overrides=cfg.reference_joint_positions)
        self.target_error = left.closure_error(self.model, left.make_initial_state(self.model, cfg.initial_state))

        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=2),
            rigid_options=gs.options.RigidOptions(enable_collision=False, tolerance=1e-5),
            viewer_options=gs.options.ViewerOptions(
                res=(1440, 900), refresh_rate=30, realtime_factor=None,
                enable_default_keybinds=False, enable_help_text=False,
                camera_pos=(1.55, -2.4, 1.65), camera_lookat=(0.32, 0.13, 0.78), camera_fov=31,
            ),
            show_viewer=show_viewer,
        )
        self.robot = self.scene.add_entity(gs.morphs.MJCF(file=str(cfg.model)))
        self.scene.build()

        self.joint_names = tuple(self.model.joint(index).name for index in range(self.model.njnt))
        self.dofs = [self.robot.get_joint(name).dof_start - self.robot.dof_start for name in self.joint_names]
        spring_names = (left.SPRING_JOINT,) if left.SPRING_JOINT in self.joint_names else ()
        driven_names = (*left.ACTIVE_JOINTS.values(), left.WHEEL_JOINT, *spring_names)
        self.drive_dofs = [self.dofs[self.joint_names.index(name)] for name in driven_names]
        self.control_columns = [
            self.model.actuator(name).id for name in (*left.ACTIVE_ACTUATORS.values(), left.WHEEL_ACTUATOR)
        ]
        self.angle_columns = [1 + self.model.joint(name).qposadr[0] for name in left.ACTIVE_JOINTS.values()]
        self.speed_columns = [1 + self.model.nq + self.model.joint(name).dofadr[0] for name in left.ACTIVE_JOINTS.values()]
        self.read_dofs = self.drive_dofs[:2]
        self.spring_dofs = self.drive_dofs[3:]
        self.spring_signs = self.robot.get_dofs_position().new_tensor(gas_spring_extension_signs(self.robot, spring_names))
        unlimited = self.drive_dofs[2:]
        self.robot.set_dofs_force_range([-math.inf] * len(unlimited), [math.inf] * len(unlimited), unlimited)

        joint_values = [getattr(self.robot, f"get_dofs_{name}")(self.dofs).tolist() for name in JOINT_FIELDS]
        env_cfg = get_env_cfg()
        spring_values = [env_cfg[f"gas_spring_{name}"] for name in SPRING_FIELDS[:-1]]
        self.defaults = Parameters(
            tuple(zip(*joint_values, strict=True)),
            (*spring_values, GAS_SPRING_STROKE_AT_ZERO_POSITION),
            (0.0, 0.0),
        )
        self.parameters = self.defaults
        self.spring = dict(zip(SPRING_FIELDS, self.defaults.spring, strict=True))
        self.logs = {}
        self.playing = False
        self.loop = False
        self.speed = 1.0
        self.message = ""
        self.commands = SimpleQueue()

    def open(self, path, start=0.0, end=None):
        if path not in self.logs:
            self.logs[path] = self.left.load_log(path, self.model, self.cfg)
        log = self.logs[path]
        segment = self.prepare(log, start, float(log.times[-1]) if end is None else end, self.parameters.offsets)
        self.path, self.log = path, log
        self.restart(segment)
        self.playing = False

    def prepare(self, log, start, end, offsets):
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= log.times[-1] + 1e-9):
            raise ValueError(f"Enter a playback range within 0 to {log.times[-1]:.3f} s.")
        row = int(np.searchsorted(log.times, start - 1e-9))
        start = float(log.times[row])
        steps = math.floor((end - start) / self.dt + 1e-8)
        if steps < 1:
            raise ValueError("Playback range must contain at least one simulation step.")
        times = start + np.arange(steps + 1) * self.dt
        seed = self.reference.copy()
        seed[list(log.state_columns)] = log.measurements[row]
        seed[self.angle_columns] += offsets
        seed = self.left.project_initial_state(self.model, seed, self.target_error)

        columns = [log.state_columns.index(column) for column in self.angle_columns + self.speed_columns]
        observed = log.measurements[:, columns]
        inputs = log.controls[:, self.control_columns]
        measured = np.column_stack([np.interp(times, log.times, values) for values in observed.T])
        controls = np.column_stack([np.interp(times, log.times, values) for values in inputs.T])
        rows = slice(row, np.searchsorted(log.times, end + 1e-9, side="right"))
        recorded = np.column_stack((observed[rows], inputs[rows, :2]))
        return Segment(start, end, log.times[rows], recorded, times, measured, controls, seed)

    def restart(self, segment):
        self.scene.reset()
        q, dq = np.split(segment.initial_state[1:], [self.model.nq])
        self.robot.set_dofs_position(q, self.dofs, zero_velocity=True)
        self.robot.set_dofs_velocity(dq, self.dofs)
        self.segment = segment
        self.history = np.empty_like(segment.measured)
        self.index = 0
        self.failed = False
        self.error_sum = np.zeros(self.history.shape[1])
        self.record_sample()
        self.message = ""

    def replay(self, start, end, parameters):
        parameters.validate()
        segment = self.prepare(self.log, start, end, parameters.offsets)
        self.set_parameters(parameters, preserve_velocity=False)
        self.restart(segment)
        self.playing = True

    def apply(self, parameters):
        parameters.validate()
        segment = None
        if parameters.offsets != self.parameters.offsets:
            segment = self.prepare(self.log, self.segment.start, self.segment.end, parameters.offsets)
        self.set_parameters(parameters, preserve_velocity=segment is None)
        if segment is not None:
            self.restart(segment)
            self.message = "Offsets applied. Playback returned to the start of the range."
        else:
            self.message = "Parameters applied."

    def set_parameters(self, parameters, *, preserve_velocity):
        for field, values, previous in zip(JOINT_FIELDS, zip(*parameters.joints), zip(*self.parameters.joints), strict=True):
            if values != previous:
                # Genesis 刷新 armature 相关惯量时会重新设置姿态，保留热调前的速度。
                velocity = self.robot.get_dofs_velocity() if field == "armature" and preserve_velocity else None
                getattr(self.robot, f"set_dofs_{field}")(values, self.dofs)
                if velocity is not None:
                    self.robot.set_dofs_velocity(velocity)
        self.parameters = parameters
        self.spring = dict(zip(SPRING_FIELDS, parameters.spring, strict=True))

    def toggle_playing(self):
        if self.failed or self.index == len(self.segment.times) - 1:
            self.restart(self.segment)
        self.playing = not self.playing

    def record_sample(self):
        q = np.asarray(self.robot.get_dofs_position(self.read_dofs).tolist())
        dq = self.robot.get_dofs_velocity(self.read_dofs).tolist()
        self.history[self.index] = (*(q - self.parameters.offsets), *dq)
        self.error_sum += (self.history[self.index] - self.segment.measured[self.index]) ** 2

    def step(self):
        controls = tuple(self.segment.controls[self.index])
        if self.spring_dofs:
            q = self.robot.get_dofs_position(self.spring_dofs)
            dq = self.robot.get_dofs_velocity(self.spring_dofs)
            force = gas_spring_force(q, dq, extension_sign=self.spring_signs, **self.spring)
            controls += (force.item(),)
        self.robot.control_dofs_force(controls, self.drive_dofs)
        self.scene.step(update_visualizer=False)
        if self.scene.rigid_solver.get_error_envs_mask().any().item():
            raise RuntimeError("Genesis reported a physics error.")
        self.index += 1
        self.record_sample()
        if self.index == len(self.segment.times) - 1:
            self.playing = False
            self.message = "Playback finished."

    def snapshot(self):
        # 已发布的前缀只读。下一轮回放会分配新的 history。
        return Snapshot(
            self.path, float(self.log.times[-1]), self.segment, self.history[:self.index + 1],
            self.index, self.playing, self.message, tuple(np.sqrt(self.error_sum / (self.index + 1))),
        )

    def run_viewer(self, panel):
        viewer = self.scene.viewer
        next_step = next_draw = time.monotonic()
        while viewer.is_alive():
            try:
                while True:
                    self.commands.get_nowait()()
                    next_step = time.monotonic()
            except Empty:
                pass
            except (ValueError, OSError) as exc:
                self.message = str(exc)

            now = time.monotonic()
            if self.playing and now >= next_step:
                try:
                    self.step()
                    if not self.playing and self.loop:
                        self.restart(self.segment)
                        self.playing = True
                except RuntimeError as exc:
                    self.playing = False
                    self.failed = True
                    self.message = str(exc)
                next_step = max(next_step + self.dt / self.speed, now - 0.05)

            if now >= next_draw:
                panel.snapshot = self.snapshot()
                viewer.update(force=not self.playing)
                next_draw = now + 1 / 30
            if self.playing:
                delay = min(next_step, next_draw) - time.monotonic()
            else:
                next_step = now
                delay = next_draw - time.monotonic()
            if delay > 0:
                time.sleep(min(delay, 0.01))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, help="初始左腿 CSV，默认选择 logs/sysid 中的 left_leg_swing.csv 或第一个左腿日志")
    parser.add_argument("--log-dir", type=Path, default=Path("logs/sysid"), help="扫描 left_leg*.csv 的目录")
    parser.add_argument("--start", type=float, default=0.0, help="回放起始时间，相对于 CSV 首帧，单位 s")
    parser.add_argument("--end", type=float, help="回放结束时间，相对于 CSV 首帧，单位 s")
    parser.add_argument("--model", type=Path, help="左腿 MJCF，默认与离线辨识一致")
    parser.add_argument("--initial-state", type=Path, help="配套悬空初态 NPZ，默认与离线辨识一致")
    parser.add_argument("--gpu", action="store_true", help="使用 Genesis GPU 后端，默认 CPU")
    parser.add_argument("--no-vis", action="store_true", help="无窗口运行一遍并打印 RMSE")
    args = parser.parse_args(argv)

    paths = sorted(path.resolve() for path in args.log_dir.glob("left_leg*.csv"))
    if args.log is not None:
        path = args.log.resolve()
        if path not in paths:
            paths.insert(0, path)
    elif paths:
        path = next((path for path in paths if path.name == "left_leg_swing.csv"), paths[0])
    else:
        parser.error(f"{args.log_dir} 没有 left_leg*.csv，请使用 --log 指定文件")

    import genesis as gs

    gs.init(backend=gs.gpu if args.gpu else gs.cpu, logging_level="warning", performance_mode=True)
    try:
        replay = Replay(gs, show_viewer=not args.no_vis, model_path=args.model, initial_state=args.initial_state)
        replay.open(path, args.start, args.end)
        if args.no_vis:
            replay.playing = True
            while replay.playing:
                replay.step()
            result = replay.snapshot()
            front_q, rear_q, front_dq, rear_dq = result.rmse
            print(f"{path.name} [{result.segment.start:.3f}, {result.segment.times[-1]:.3f}] s, {result.index} steps")
            print(f"Angle RMSE (front/rear) {front_q:.6f} / {rear_q:.6f} rad")
            print(f"Speed RMSE (front/rear) {front_dq:.6f} / {rear_dq:.6f} rad/s")
        else:
            from .replay_panel import ReplayPanel

            panel = ReplayPanel(replay, paths)
            replay.scene.viewer.add_plugin(panel)
            replay.run_viewer(panel)
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError, gs.GenesisException) as exc:
        parser.exit(1, f"SysID replay: {exc}\n")
    finally:
        gs.destroy()


if __name__ == "__main__":
    main()
