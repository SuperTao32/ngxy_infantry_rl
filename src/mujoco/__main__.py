"""加载 Genesis checkpoint，在 MuJoCo 中执行 sim2sim 和 Actor Probe。"""

import argparse
import csv
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

import mujoco
from rsl_rl.utils import resolve_callable
import torch

from src.genesis.action_delay import add_action_delay_argument, apply_action_delay_argument
from src.genesis.config import FRAMEWORK
from src.genesis.motor import ACTUATOR_DELAY_KEYS, add_actuator_delay_arguments, apply_actuator_delay_arguments
from src.genesis.observation_delay import add_obs_delay_substeps_argument, apply_obs_delay_substeps_argument
from src.genesis.tools.run_utils import load_run_configs, resolve_checkpoint, resolve_run_dir
from tools.actor_probe import IMU_ANGLE_FIELDS, IMU_POSITION_FIELDS, SIMULATION_SWITCHES
from tools.actor_probe.__main__ import NGXY_POSE_DIR, ProbeSession, print_frame
from tools.actor_probe.inference import ActorProbe
from tools.actor_probe.pose_geometry import RPY_FIELDS

from .pose import MujocoProbePose
from .rmuc2027 import B_RED_CLEARANCE
from .simulation import MujocoSimulation


PROJECT_ROOT = Path(__file__).resolve().parents[2]
KEYBOARD_HELP = (
    "窗口快捷键：P 运行/暂停，N 单步，↑/↓ 或 W/S 调速度，←/→ 或 A/D 调转向，"
    "PgUp/PgDn 调高度，空格停车，Backspace 按所选姿态复位。"
    "左键旋转，右键平移，滚轮缩放，F 切换跟随，Enter 重新对准机器人并跟随。"
)


def _parser(templates):
    parser = argparse.ArgumentParser(
        prog="python -m src.mujoco", description="在 MuJoCo 中运行 Genesis 底盘策略，查看实际输入、输出和执行器目标",
        epilog=KEYBOARD_HELP,
    )
    parser.add_argument("-e", "--exp-name", default="wheel_leg_infantry")
    parser.add_argument("--log-root", default="logs")
    parser.add_argument("--version")
    checkpoints = parser.add_mutually_exclusive_group()
    checkpoints.add_argument("--checkpoint", "--ckpt", type=int, help="checkpoint 轮数，默认使用最新一份")
    checkpoints.add_argument("--checkpoint-path", type=Path, help="指定 .pt 文件，同目录需要 cfgs.pkl")
    parser.add_argument("--scene", choices=("flat", "stairs_up", "rmuc2027"), default="flat", help="平地、20 cm 单级上台阶或 RMUC2027 场地")
    parser.add_argument("--tunnel-height", type=float, help="RMUC2027 红方 B 洞净高（m），默认 0.25")
    parser.add_argument("--highland-collision", choices=("box", "hfield"), help="RMUC2027 中央高地入口碰撞体，默认 box，hfield 使用原高度场")
    parser.add_argument("--no-vis", action="store_true", help="无窗口运行")
    parser.add_argument("--steps", type=int, help="执行的策略周期数。无窗口模式默认只做一次静态推理")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--torque-output", action=argparse.BooleanOptionalAction, default=True, help="启用腿电机和轮电机力矩")
    for name, label in SIMULATION_SWITCHES.items():
        parser.add_argument("--" + name.replace("_", "-"), action=argparse.BooleanOptionalAction, help=f"覆盖 {label} 开关")
    add_action_delay_argument(parser)
    add_actuator_delay_arguments(parser)
    add_obs_delay_substeps_argument(parser)
    parser.add_argument("--reset-pose", choices=tuple(templates), help="启动时使用恢复姿态模板")
    parser.add_argument("--rpy", nargs=3, type=float, metavar=("ROLL", "PITCH", "YAW"), help="初始车身姿态（度）")
    parser.add_argument("--height", type=float, help="初始车身高度（m）")
    parser.add_argument("--left-leg", nargs=2, type=float, metavar=("ANGLE_DEG", "LENGTH_M"))
    parser.add_argument("--right-leg", nargs=2, type=float, metavar=("ANGLE_DEG", "LENGTH_M"))
    parser.add_argument("--imu-pos-offset", nargs=3, type=float, metavar=("X", "Y", "Z"), help="IMU 安装位置偏差（m）")
    parser.add_argument("--imu-rpy-offset", nargs=3, type=float, metavar=("ROLL", "PITCH", "YAW"), help="IMU 安装角度偏差（度）")
    parser.add_argument("--command", nargs=3, type=float, metavar=("VX", "WZ", "HEIGHT"), help="前进速度（m/s）、偏航角速度（rad/s）、高度（m）")
    parser.add_argument("--output", type=Path, help="将推理帧写入 Actor Probe CSV")
    return parser


def _load_policy(saved, env, train_cfg):
    # RSL-RL 构造分布时会 pop 嵌套配置，比较多份权重时需要保留原配置。
    actor_cfg = deepcopy(train_cfg["actor"])
    actor_class = resolve_callable(actor_cfg.pop("class_name"))
    obs_groups = train_cfg["obs_groups"]
    if tuple(obs_groups.get("actor", ())) != ("policy",):
        raise ValueError("checkpoint 的 actor 观测组必须为 ['policy']")
    policy = actor_class(env.get_observations(), obs_groups, "actor", env.num_actions, **actor_cfg)
    try:
        policy.load_state_dict(saved["actor_state_dict"])
    except RuntimeError as exc:
        raise ValueError(f"checkpoint 与当前观测或网络配置不兼容\n{exc}") from exc
    return policy.eval()


def _tof_observation_enabled(configs, saved):
    state = (saved.get("infos") or {}).get("infantry_env") or {}
    iteration = state.get("iteration", int(saved.get("iter", -1)) + 1)
    curriculum = configs["curriculum_cfg"]
    enabled = False
    if curriculum.get("enabled", False):
        for stage in curriculum.get("stages", ()):
            if stage["start_iteration"] > iteration:
                break
            enabled = stage.get("targets", {}).get("tof", {}).get("enabled", enabled)
    return enabled


def _keyboard_ranges(configs):
    """取 checkpoint 基础配置和所有课程阶段中每个命令轴的最宽范围。"""
    stages = configs["curriculum_cfg"].get("stages", ())
    sources = [configs["command_cfg"], *(stage.get("targets", {}).get("command_ranges", {}) for stage in stages)]
    ranges = {}
    for name in ("lin_vel_range", "ang_vel_range", "base_height_range"):
        bounds = [source[name] for source in sources if name in source]
        if name != "base_height_range":
            bounds.append((0.0, 0.0))  # 单向速度区间也允许停车。
        ranges[name] = (min(low for low, _ in bounds), max(high for _, high in bounds))
    return ranges


def _setup_session(session, args):
    edits = {}
    if args.rpy is not None:
        edits.update(zip(RPY_FIELDS, args.rpy, strict=True))
    if args.height is not None:
        edits["height_m"] = args.height
    for side in ("left", "right"):
        leg = getattr(args, f"{side}_leg")
        if leg is not None:
            edits[f"{side}_leg_angle_deg"], edits[f"{side}_leg_length_m"] = leg
    if edits:
        session.place(edits)
    offsets = {}
    if args.imu_pos_offset is not None:
        offsets.update(zip(IMU_POSITION_FIELDS, args.imu_pos_offset, strict=True))
    if args.imu_rpy_offset is not None:
        offsets.update(zip(IMU_ANGLE_FIELDS, args.imu_rpy_offset, strict=True))
    if offsets:
        session.set_imu_mount(offsets)
    if args.command is not None:
        session.set_command(args.command)


def main(argv=None):
    templates = {path.stem: path for path in sorted(NGXY_POSE_DIR.glob("*.json")) if path.is_file()}
    parser = _parser(templates)
    args = parser.parse_args(argv)
    if args.tunnel_height is not None and args.scene != "rmuc2027":
        parser.error("--tunnel-height 需要 --scene rmuc2027")
    if args.highland_collision is not None and args.scene != "rmuc2027":
        parser.error("--highland-collision 需要 --scene rmuc2027")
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
        if configs.get("framework") != FRAMEWORK:
            raise ValueError(f"请选择框架为 {FRAMEWORK} 的训练 checkpoint")
        env_cfg, obs_cfg = configs["env_cfg"], configs["obs_cfg"]
        apply_action_delay_argument(parser, env_cfg, args.action_delay_substeps)
        apply_actuator_delay_arguments(parser, env_cfg, args)
        apply_obs_delay_substeps_argument(parser, obs_cfg, args.obs_delay_substeps)
        overrides = {name: getattr(args, name) for name in SIMULATION_SWITCHES if getattr(args, name) is not None}
        if any(getattr(args, key) is not None for key in ACTUATOR_DELAY_KEYS) and args.motor_torque_model is not False:
            overrides["motor_torque_model"] = True

        model_path = PROJECT_ROOT / Path(env_cfg["robot_mjcf"]).expanduser()
        if model_path.parent.parent.name != NGXY_POSE_DIR.name:
            if args.reset_pose is not None:
                raise ValueError("--reset-pose 需要 ngxy_infantry_v1 车型")
            templates = {}
        torch.manual_seed(args.seed)
        torch.set_num_threads(1)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        env = MujocoSimulation(
            model_path, env_cfg, obs_cfg, configs["command_cfg"], scene=args.scene,
            tunnel_height=args.tunnel_height if args.tunnel_height is not None else B_RED_CLEARANCE,
            highland_collision=args.highland_collision or "box",
            tof_observation_enabled=_tof_observation_enabled(configs, saved),
        )
        policy = _load_policy(saved, env, configs["train_cfg"])
        del saved
        pose = MujocoProbePose(env, model_path)
        probe = ActorProbe(env, policy, motor_targets=env.motor_targets)

        with ExitStack() as stack, torch.inference_mode():
            writer = None
            stream = None

            def record(snapshot):
                nonlocal writer
                if stream is not None:
                    row = snapshot.csv_row()
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=tuple(row))
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()

            session = ProbeSession(
                env, probe, pose, record, reset_templates=templates, initial_template=args.reset_pose,
                torque_output_enabled=args.torque_output, simulation_overrides=overrides, sample_motor_torques=env.sample_motor_torques,
            )
            _setup_session(session, args)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                stream = stack.enter_context(args.output.open("w", encoding="utf-8", newline=""))

            print(f"[sim2sim] {checkpoint}  /  {model_path}  /  {args.scene}", flush=True)
            session.sample(advance=False)
            if args.no_vis:
                for _ in range(args.steps or 0):
                    session.sample(advance=True)
                if stream is None:
                    print_frame(session.snapshot)
            elif args.steps != 0:
                from .viewer import show

                print(f"[sim2sim] {KEYBOARD_HELP}", flush=True)
                show(session, args.steps, command_ranges=_keyboard_ranges(configs))
    except (OSError, KeyError, ValueError, RuntimeError, mujoco.FatalError) as exc:
        parser.exit(1, f"[sim2sim] {exc}\n")


if __name__ == "__main__":
    main()
