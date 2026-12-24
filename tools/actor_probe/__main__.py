"""交互摆放轮腿机器人，逐帧检查部署策略的输入和输出。"""

from __future__ import annotations

import argparse
import csv
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Lock
from time import sleep
from typing import TYPE_CHECKING

import torch

from src.genesis.action_delay import add_action_delay_argument, apply_action_delay_argument
from src.genesis.config import FRAMEWORK, env_kwargs, get_env_cfg
from src.genesis.motor import ACTUATOR_DELAY_KEYS, add_actuator_delay_arguments, apply_actuator_delay_arguments
from src.genesis.observation_delay import add_obs_delay_substeps_argument, apply_obs_delay_substeps_argument
from src.genesis.robust.randomization_config import apply_randomization_arguments
from src.genesis.tasks.recovery.reset_pose import RESET_POSE_DIR
from src.genesis.terrains import default_terrain_cfg
from src.genesis.tools.run_utils import load_run_configs, resolve_checkpoint, resolve_run_dir

from . import GENESIS_SIMULATION_SWITCHES, IMU_ANGLE_FIELDS, IMU_POSITION_FIELDS, SIMULATION_SWITCHES
from .inference import IMU_AXES, IMU_UNITS

if TYPE_CHECKING:
    from .inference import ActionRow, ActorProbeFrame

NGXY_POSE_DIR = RESET_POSE_DIR / "ngxy_infantry_v1"
TORQUE_TIME_CONSTANTS = ("joint_torque_time_constant_s", "wheel_torque_time_constant_s")
DC_MOTOR_CONFIGS = ("joint_dc_motor", "wheel_dc_motor")
TORQUE_RESPONSE_VALUES = (*TORQUE_TIME_CONSTANTS, *ACTUATOR_DELAY_KEYS)


@dataclass(frozen=True)
class Snapshot:
    step: int
    time_s: float
    preview: bool
    pose: dict[str, float]
    frame: ActorProbeFrame
    torque_output_enabled: bool = True
    simulation_options: dict[str, bool] = field(default_factory=dict)
    leg_motor_bias: dict[str, float] = field(default_factory=dict)
    imu_mount: dict[str, float] = field(default_factory=dict)
    imu_acceleration: tuple[float, float, float] | None = None

    def csv_row(self):
        row = {
            "step": self.step, "sim_time_s": self.time_s, "mode": "preview" if self.preview else "step",
            "torque_output_enabled": self.torque_output_enabled, **self.simulation_options, **self.pose,
            **{f"leg_motor_bias_{name}_rad": value for name, value in self.leg_motor_bias.items()},
            **{f"imu_mount_{name}": value for name, value in self.imu_mount.items()},
        }
        for axis, value in zip(IMU_AXES, self.imu_acceleration or (None,) * 3, strict=True):
            row[f"imu_lin_acc_{axis}_m_s2"] = value
        for obs in self.frame.observations:
            key = f"obs_{obs.index:03d}_{obs.name}"
            row[f"{key}_physical"] = obs.physical
            row[f"{key}_input"] = obs.input
        for action in self.frame.actions:
            key = f"action_{action.index:02d}_{action.name}"
            row[f"{key}_raw"] = action.raw
            row[f"{key}_target"] = action.target
            row[f"{key}_applied"] = action.applied
        return row


@dataclass(frozen=True)
class PlotSample:
    time_s: float
    actions: tuple[ActionRow, ...]
    torques: tuple[float, ...] | None
    imu: dict[str, float | None]


class ProbeSession:
    """仿真线程处理请求，渲染线程读取已发布的 CPU 读数。"""

    plot_window_s = 5.0

    def __init__(
        self, env, probe, pose, record, *, reset_templates, initial_template=None, torque_output_enabled=True, simulation_overrides=None,
        sample_motor_torques=None,
    ):
        self.env = env
        self.probe = probe
        self.pose = pose
        self.record = record
        self.reset_templates = reset_templates
        self.requests = SimpleQueue()
        self.running = False
        self.torque_output_enabled = torque_output_enabled
        self._read_motor_torques = sample_motor_torques if sample_motor_torques is not None else self._genesis_motor_torques
        if sample_motor_torques is None:
            self.motor_dof_indices = torch.cat((env.joints_dof_idx, env.wheels_dof_idx))
            self.zero_motor_torque = env.joint_pos.new_zeros((env.num_envs, self.motor_dof_indices.numel()))
        self.leg_motor_bias = dict.fromkeys(env.env_cfg["joint_names"], 0.0)
        self.imu_mount = dict.fromkeys((*IMU_POSITION_FIELDS, *IMU_ANGLE_FIELDS), 0.0)
        self.steps = 0
        self.error = ""
        self.visual_dirty = True
        self.snapshot = None
        self._step_torques = None
        self._plot_lock = Lock()
        self._plot_history = deque(maxlen=ceil(self.plot_window_s / env.dt) + 1)
        torque_model_enabled = any(env.env_cfg.get(key) is not None for key in DC_MOTOR_CONFIGS) or any(
            float(env.env_cfg.get(key, 0.0)) for key in TORQUE_RESPONSE_VALUES
        )
        motor_cfg = env.env_cfg if torque_model_enabled else get_env_cfg()
        self._torque_response_cfg = {key: motor_cfg[key] for key in (*TORQUE_RESPONSE_VALUES, *DC_MOTOR_CONFIGS) if key in motor_cfg}
        self.simulation_options = {
            "action_delay": env.env_cfg["simulate_action_latency"],
            "obs_delay": False,
            "motor_torque_model": torque_model_enabled,
        }
        if hasattr(env, "sensor_noise"):
            self.simulation_options["sensor_noise"] = env.sensor_noise.config["enabled"]
        self.configure_simulation({
            **self.simulation_options,
            "obs_delay": env.obs_cfg.get("random_delay", False),
            **(simulation_overrides or {}),
        })
        self.reset(initial_template)

    def configure_simulation(self, options):
        previous = self.simulation_options
        action_changed = previous.get("action_delay") != options["action_delay"]
        torque_changed = previous.get("motor_torque_model") != options["motor_torque_model"]
        if action_changed:
            self.env._configure_action_delay({**self.env.env_cfg, "simulate_action_latency": options["action_delay"]})
        if torque_changed:
            motor_cfg = self._torque_response_cfg if options["motor_torque_model"] else {}
            self.env._configure_torque_response(motor_cfg)
            self.env.joint_motor_torque.zero_()
            self.env.wheel_motor_torque.zero_()
        if previous.get("obs_delay") != options["obs_delay"]:
            self.env.set_observation_delay_enabled(options["obs_delay"])
        if previous.get("sensor_noise") != options.get("sensor_noise"):
            self.pose.set_sensor_noise(options["sensor_noise"], stationary=not self._has_physics_sample)
        self.simulation_options = options

    def reset(self, template=None):
        self.pose.reset(self.reset_templates[template] if template is not None else None)
        self.probe.reset()
        self.editor_pose = self.pose.read()
        self.command = tuple(self.env.commands[0, :3].tolist())
        self.reset_template = template
        self.running = False
        self._has_physics_sample = False
        self.visual_dirty = True
        with self._plot_lock:
            self._plot_history.clear()

    def place(self, values):
        self.pose.apply(values)
        self.probe.reset()
        self.editor_pose = {**self.editor_pose, **values}
        self._has_physics_sample = False
        self.visual_dirty = True
        with self._plot_lock:
            self._plot_history.clear()

    def set_command(self, command):
        values = self.env.commands.new_tensor(command)
        if not values.isfinite().all():
            raise ValueError("Commands must be finite in the simulator's numeric range.")
        self.env.commands[0, :3] = values
        self.env._update_observations()
        self.command = tuple(command)

    def set_leg_motor_bias(self, changes):
        values = {**self.leg_motor_bias, **changes}
        self.env.set_fixed_motor_offsets(tuple(values.values()))
        self.leg_motor_bias = values

    def set_imu_mount(self, changes):
        if changes.keys() - self.imu_mount.keys():
            raise ValueError("Unknown IMU mount offset field.")
        values = {**self.imu_mount, **changes}
        self.env.set_imu_mount_offsets(
            tuple(values[key] for key in IMU_POSITION_FIELDS), tuple(values[key] for key in IMU_ANGLE_FIELDS),
        )
        self.imu_mount = values

    def _genesis_motor_torques(self, enabled):
        if not enabled:
            self.env.robot.control_dofs_force(self.zero_motor_torque, self.motor_dof_indices)
            self.env.joint_motor_torque.zero_()
            self.env.wheel_motor_torque.zero_()
        if self._step_torques is None:
            return self.env.robot.get_dofs_control_force(self.motor_dof_indices)

    def _sample_motor_torques(self):
        torques = self._read_motor_torques(self.torque_output_enabled)
        if self._step_torques is None:
            # 与本帧速度对齐，每拍只记录第一个物理子步使用的力矩。
            self._step_torques = torques

    def sample(self, *, advance):
        pose = self.pose.read()
        actions, frame = self.probe.sample(advance=advance)
        step = self.steps
        torques = None
        acceleration = None
        if self._has_physics_sample or self.simulation_options.get("sensor_noise"):
            acceleration = tuple(self.env.get_imu_acceleration()[0].cpu().tolist())
        if advance:
            self._step_torques = None
            _, _, dones, _ = self.env.step(actions, after_motor_control=self._sample_motor_torques)
            self._has_physics_sample = True
            if self._step_torques is not None:
                torques = tuple(self._step_torques[0].cpu().tolist())
            if self.torque_output_enabled:
                frame = self.probe.read_applied(frame)
            self.probe.reset(dones)
            self.steps += 1
        snapshot = Snapshot(
            step, step * self.env.dt, not advance, pose, frame,
            torque_output_enabled=self.torque_output_enabled, simulation_options=self.simulation_options, leg_motor_bias=self.leg_motor_bias,
            imu_mount=self.imu_mount, imu_acceleration=acceleration,
        )
        self.snapshot = snapshot
        imu = {row.name: row.physical for row in frame.observations if row.name.partition(".")[0] in IMU_UNITS}
        if acceleration is not None:
            imu.update((f"imu_lin_acc.{axis}", value) for axis, value in zip(IMU_AXES, acceleration, strict=True))
        with self._plot_lock:
            # 暂停时的预览和随后执行的同一拍共用时间戳。
            if self._plot_history and self._plot_history[-1].time_s == snapshot.time_s:
                self._plot_history.pop()
            self._plot_history.append(PlotSample(snapshot.time_s, frame.actions, torques, imu))
        self.record(snapshot)

    def plot_samples(self):
        with self._plot_lock:
            return tuple(self._plot_history)

    def update(self, *, run_steps=1):
        preview = False
        single_steps = 0
        while True:
            try:
                request, value = self.requests.get_nowait()
            except Empty:
                break
            try:
                if request == "reset":
                    self.reset(value)
                    self.error = ""
                    preview = True
                    single_steps = 0
                elif request == "run":
                    self.running = value
                    if not value:
                        self.editor_pose = self.pose.read()
                        self.error = ""
                elif request == "step" and not self.running:
                    single_steps += 1
                elif request == "pose" and not self.running:
                    self.place(value)
                    self.error = ""
                    preview = True
                elif request == "command":
                    self.set_command(value)
                    preview = True
                elif request == "torque_output":
                    self.torque_output_enabled = value
                    preview = True
                elif request == "simulation":
                    name, enabled = value
                    self.configure_simulation({**self.simulation_options, name: enabled})
                    preview = True
                elif request == "leg_motor_bias":
                    self.set_leg_motor_bias(value)
                    self.error = ""
                    preview = True
                elif request == "imu_mount":
                    self.set_imu_mount(value)
                    self.error = ""
                    preview = True
            except ValueError as exc:
                self.error = str(exc)
                if request == "pose":
                    # 通知面板恢复为最近一次应用成功的数值。
                    self.editor_pose = self.editor_pose.copy()
                elif request == "leg_motor_bias":
                    self.leg_motor_bias = self.leg_motor_bias.copy()
                elif request == "imu_mount":
                    self.imu_mount = self.imu_mount.copy()

        if self.running:
            for _ in range(run_steps):
                self.sample(advance=True)
            if not run_steps and preview:
                self.sample(advance=False)
        elif single_steps:
            for _ in range(single_steps):
                self.sample(advance=True)
            self.editor_pose = self.pose.read()
            self.error = ""
        elif preview:
            self.sample(advance=False)


def parse_args(argv):
    templates = {path.stem: path for path in sorted(NGXY_POSE_DIR.glob("*.json")) if path.is_file()}
    parser = argparse.ArgumentParser(
        prog="python -m tools.actor_probe", description="在 Genesis 中调整车身和双腿姿态，检查 actor 的实际输入和输出。",
    )
    parser.add_argument("-e", "--exp-name", default="wheel_leg_infantry")
    parser.add_argument("--log-root", default="logs")
    parser.add_argument("--version")
    checkpoints = parser.add_mutually_exclusive_group()
    checkpoints.add_argument("--checkpoint", "--ckpt", type=int, help="checkpoint 轮数，默认使用最新一份")
    checkpoints.add_argument("--checkpoint-path", type=Path, help="直接指定 .pt 文件，同目录需有 cfgs.pkl")
    parser.add_argument("--cpu", action="store_true", help="使用 CPU 后端")
    parser.add_argument("--no-vis", action="store_true", help="无窗口运行，默认仅推理一次")
    parser.add_argument("--steps", type=int, help="启动后执行指定数量的物理步并退出")
    parser.add_argument(
        "--torque-output", action=argparse.BooleanOptionalAction, default=True,
        help="启用腿电机与轮电机力矩输出，默认开启",
    )
    for name, label in SIMULATION_SWITCHES.items():
        parser.add_argument(
            "--" + name.replace("_", "-"), action=argparse.BooleanOptionalAction, default=None,
            help=f"覆盖 {label} 开关，默认沿用 checkpoint 配置",
        )
    parser.add_argument(
        "--sensor-noise", action=argparse.BooleanOptionalAction, default=False,
        help="启用 IMU 六轴和关节、轮子反馈噪声，默认关闭",
    )
    add_action_delay_argument(parser)
    add_actuator_delay_arguments(parser)
    add_obs_delay_substeps_argument(parser)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reset-pose", choices=tuple(templates), help="启动时使用指定的新车复位模板")
    parser.add_argument("--rpy", nargs=3, type=float, metavar=("ROLL", "PITCH", "YAW"), help="初始车身姿态，单位为度")
    parser.add_argument("--height", type=float, help="初始车身高度，单位为米")
    parser.add_argument("--left-leg", nargs=2, type=float, metavar=("ANGLE_DEG", "LENGTH_M"))
    parser.add_argument("--right-leg", nargs=2, type=float, metavar=("ANGLE_DEG", "LENGTH_M"))
    parser.add_argument("--imu-pos-offset", nargs=3, type=float, metavar=("X", "Y", "Z"), help="IMU 安装位置偏差，单位为米")
    parser.add_argument("--imu-rpy-offset", nargs=3, type=float, metavar=("ROLL", "PITCH", "YAW"), help="IMU 安装角度偏差，单位为度")
    parser.add_argument(
        "--command", nargs=3, type=float, metavar=("VX", "WZ", "HEIGHT"),
        help="前进速度 (m/s)、偏航角速度 (rad/s)、高度指令 (m)",
    )
    parser.add_argument("--output", type=Path, help="将推理帧写入 CSV")
    args = parser.parse_args(argv)
    if args.steps is not None and args.steps < 0:
        parser.error("--steps 必须大于等于 0")
    try:
        checkpoint = args.checkpoint_path
        if checkpoint is None:
            run_dir = resolve_run_dir(args.log_root, args.exp_name, args.version, require_checkpoint=True)
            checkpoint = resolve_checkpoint(run_dir, args.checkpoint)
        else:
            checkpoint = checkpoint.expanduser()
            if not checkpoint.is_file():
                raise FileNotFoundError(f"找不到 checkpoint {checkpoint}")
        configs = load_run_configs(checkpoint.parent)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    framework = configs.get("framework")
    if framework != FRAMEWORK:
        parser.error(f"请选择框架为 {FRAMEWORK} 的训练 checkpoint，当前配置为 {framework!r}")
    if "terrain_cross" not in configs["env_cfg"]:
        parser.error("保存的环境配置缺少 terrain_cross，无法用当前 Genesis 环境重建该次训练")
    if Path(configs["env_cfg"].get("robot_mjcf") or "").parent.parent.name != NGXY_POSE_DIR.name:
        if args.reset_pose is not None:
            parser.error("--reset-pose 需要使用 ngxy_infantry_v1 车型的 checkpoint")
        templates = {}
    return parser, args, checkpoint, configs, templates


def main(argv=None):
    parser, args, checkpoint, configs, templates = parse_args(argv)
    import genesis as gs

    from src.genesis.policy_runner import PolicyRunner
    from src.genesis.tools.interactive_env import InteractiveEnv

    from .inference import ActorProbe
    from .pose import ActorProbePose

    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = (saved.get("infos") or {}).get("infantry_env", {})
    iteration = int(state.get("iteration", int(saved["iter"]) + 1))
    del saved
    configs["env_cfg"]["terrain"] = default_terrain_cfg("plane")
    configs["env_cfg"]["show_FPS"] = False
    apply_action_delay_argument(parser, configs["env_cfg"], args.action_delay_substeps)
    apply_actuator_delay_arguments(parser, configs["env_cfg"], args)
    apply_obs_delay_substeps_argument(parser, configs["obs_cfg"], args.obs_delay_substeps)
    args.domain_rand = args.wheel_slip = False
    apply_randomization_arguments(configs["env_cfg"], configs["obs_cfg"], args)
    # 安装偏差和观测延迟由面板独立控制，ToF 始终使用标称测距。
    sensors = configs["env_cfg"]["randomization"]["sensors"]
    sensors["imu"].update(position_range_m=[[0.0, 0.0]] * 3, delay=0.0, jitter=0.0)
    sensors["tof"]["enabled"] = False
    for stage in configs["curriculum_cfg"].get("stages", []):
        stage.get("targets", {}).pop("sensor_noise", None)
    gs.init(backend=gs.cpu if args.cpu else gs.gpu, precision="32", seed=args.seed, logging_level="warning")
    with ExitStack() as stack:
        stack.callback(gs.destroy)
        env = InteractiveEnv(
            1, **env_kwargs(configs), evaluation=True, initial_training_iteration=iteration,
            steps_per_iteration=configs["train_cfg"]["num_steps_per_env"], show_viewer=not args.no_vis,
        )
        runner = PolicyRunner(env, configs["train_cfg"], None, device=str(gs.device))
        runner.load(str(checkpoint), load_cfg=dict(actor=True, critic=False, optimizer=False, iteration=False, rnd=False), map_location=str(gs.device))
        policy = runner.get_inference_policy(device=str(gs.device))
        stream = None
        writer = None

        def record(snapshot):
            nonlocal writer
            if stream is not None:
                row = snapshot.csv_row()
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=tuple(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()

        print(f"[actor_probe] {checkpoint}  /  {env.env_cfg['robot_mjcf']}", flush=True)
        with torch.inference_mode():
            values = {}
            if args.rpy is not None:
                values.update(zip(("roll_deg", "pitch_deg", "yaw_deg"), args.rpy, strict=True))
            if args.height is not None:
                values["height_m"] = args.height
            for side in ("left", "right"):
                leg = getattr(args, f"{side}_leg")
                if leg is not None:
                    values[f"{side}_leg_angle_deg"], values[f"{side}_leg_length_m"] = leg
            try:
                session = ProbeSession(
                    env, ActorProbe(env, policy), ActorProbePose(env), record,
                    reset_templates=templates, initial_template=args.reset_pose, torque_output_enabled=args.torque_output,
                    simulation_overrides={name: getattr(args, name) for name in GENESIS_SIMULATION_SWITCHES if getattr(args, name) is not None},
                )
                if values:
                    session.place(values)
                imu_mount = {}
                if args.imu_pos_offset is not None:
                    imu_mount.update(zip(IMU_POSITION_FIELDS, args.imu_pos_offset, strict=True))
                if args.imu_rpy_offset is not None:
                    imu_mount.update(zip(IMU_ANGLE_FIELDS, args.imu_rpy_offset, strict=True))
                if imu_mount:
                    session.set_imu_mount(imu_mount)
                if args.command is not None:
                    session.set_command(args.command)
            except ValueError as exc:
                parser.error(str(exc))
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                stream = stack.enter_context(args.output.open("w", encoding="utf-8", newline=""))

            session.sample(advance=False)
            if args.no_vis:
                for _ in range(args.steps or 0):
                    session.sample(advance=True)
                if stream is None:
                    print_frame(session.snapshot)
                return

            from .panel import attach_panel

            viewer = env.scene.viewer
            env.focus_viewer()
            attach_panel(viewer, session)
            session.running = args.steps is not None and args.steps > 0
            while viewer.is_alive() and (args.steps is None or session.steps < args.steps):
                session.update()
                if not session.running:
                    viewer.update(force=session.visual_dirty)
                    sleep(0.01)
                session.visual_dirty = False


def print_frame(snapshot):
    from tabulate import tabulate

    mode = "preview" if snapshot.preview else "step"
    print(f"[actor_probe] {mode} {snapshot.step} / {snapshot.time_s:.3f} s")
    print(f"Motor torque output: {'on' if snapshot.torque_output_enabled else 'off'}")
    for name, enabled in snapshot.simulation_options.items():
        print(f"{GENESIS_SIMULATION_SWITCHES[name]}: {'on' if enabled else 'off'}")
    if snapshot.imu_acceleration is not None:
        values = ", ".join(f"{value:.8g}" for value in snapshot.imu_acceleration)
        print(f"IMU acceleration (m/s²) [{values}]")
    print(tabulate(
        ((row.index, row.name, row.unit, row.physical, row.input) for row in snapshot.frame.observations),
        headers=("Index", "Observation", "Unit", "Physical", "Input"), floatfmt=".8g",
    ))
    print(tabulate(
        ((row.index, row.name, row.unit, row.raw, row.target, row.applied) for row in snapshot.frame.actions),
        headers=("Index", "Motor", "Target unit", "Raw", "Target", "Applied"), floatfmt=".8g",
    ))


if __name__ == "__main__":
    main()
