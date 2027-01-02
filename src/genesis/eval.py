"""评估入口：支持键盘控制 locomotion、jump 和 recovery。"""

import argparse
from contextlib import nullcontext
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path

from .action_delay import add_action_delay_argument, apply_action_delay_argument
from .config import FRAMEWORK, env_kwargs
from .motor import add_actuator_delay_arguments, apply_actuator_delay_arguments
from .robust.randomization_config import add_randomization_arguments, apply_randomization_arguments
from .terrains import TERRAIN_PRESETS, default_terrain_cfg, resolve_terrain_cfg
from .tools.run_utils import load_run_configs, resolve_checkpoint, resolve_run_dir


def video_writer(path, fps):
    if path is None:
        return nullcontext()
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[eval] recording: {path} ({fps} fps)")
    return imageio.get_writer(path, format="FFMPEG", fps=fps, codec="libx264")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate an infantry policy with optional keyboard locomotion, jump and recovery commands")
    parser.add_argument("-e", "--exp-name", "--exp_name", default="wheel_leg_infantry")
    parser.add_argument("--log-root", default="logs")
    parser.add_argument("--version")
    parser.add_argument("--checkpoint", "--ckpt", type=int)
    parser.add_argument("--terrain", "-terrain", choices=TERRAIN_PRESETS, default="plane")
    parser.add_argument("--difficulty", type=int)
    parser.add_argument("--terrain-size", type=float, nargs=2, metavar=("LENGTH", "WIDTH"))
    parser.add_argument("--steps", type=int, help="run until viewer closes if omitted")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vis", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--control", choices=("manual", "auto"),
                        help="default: manual with viewer, auto without viewer")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--record", nargs="?", const="", metavar="PATH",
                        help="record a tracking camera to MP4 (default: records/eval_<timestamp>.mp4)")
    parser.add_argument("--record-fps", type=int, default=30, help="video frames per simulated second (default: 30)")
    add_randomization_arguments(parser, evaluation=True)
    add_action_delay_argument(parser)
    add_actuator_delay_arguments(parser)
    args = parser.parse_args(argv)
    video_path = None
    if args.record is not None:
        video_path = Path(args.record or f"records/eval_{datetime.now():%Y%m%d_%H%M%S}.mp4")
        if video_path.suffix.lower() != ".mp4":
            parser.error("--record path must end in .mp4")
        if args.output and args.output.resolve() == video_path.resolve():
            parser.error("--record and --output must use different paths")
    if args.record_fps < 1:
        parser.error("--record-fps must be positive")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if not args.vis and args.steps is None:
        parser.error("--no-vis requires --steps")
    control = args.control or ("manual" if args.vis else "auto")
    if control == "manual" and not args.vis:
        parser.error("--control manual requires --vis for keyboard input")
    terrain = default_terrain_cfg(args.terrain)
    if args.terrain_size is not None:
        terrain["tile_size"] = args.terrain_size
    if args.difficulty is not None:
        terrain["difficulty"] = args.difficulty
    try:
        terrain = resolve_terrain_cfg(terrain)
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
    run_dir = resolve_run_dir(args.log_root, args.exp_name, args.version, require_checkpoint=True)
    checkpoint = resolve_checkpoint(run_dir, args.checkpoint)
    try:
        configs = deepcopy(load_run_configs(run_dir))
    except ValueError as exc:
        parser.error(str(exc))
    if configs.get("framework") != FRAMEWORK:
        parser.error(f"Evaluation requires a {FRAMEWORK} environment config")
    if video_path and args.record_fps * configs["env_cfg"].get("control_dt", 0.01) > 1:
        parser.error("--record-fps cannot exceed the policy control rate")
    import torch
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = (saved.get("infos") or {}).get("infantry_env", {})
    iteration = int(state.get("iteration", int(saved["iter"]) + 1))
    del saved
    configs["env_cfg"]["terrain"] = terrain
    apply_randomization_arguments(configs["env_cfg"], configs["obs_cfg"], args)
    apply_action_delay_argument(parser, configs["env_cfg"], args.action_delay_substeps)
    apply_actuator_delay_arguments(parser, configs["env_cfg"], args)
    import genesis as gs
    from .env import WheelLegInfantryEnv
    from .tools.interactive_env import InteractiveEnv
    from .policy_runner import PolicyRunner
    gs.init(backend=gs.cpu if args.cpu else gs.gpu, precision="32", seed=args.seed, logging_level="warning")
    try:
        env_class = InteractiveEnv if control == "manual" else WheelLegInfantryEnv
        env = env_class(
            1, **env_kwargs(configs), evaluation=True, initial_training_iteration=iteration,
            steps_per_iteration=configs["train_cfg"]["num_steps_per_env"], show_viewer=args.vis,
            record_video=video_path is not None,
        )
        runner = PolicyRunner(env, configs["train_cfg"], None, device=str(gs.device))
        runner.load(str(checkpoint), load_cfg=dict(actor=True, critic=True, optimizer=False, iteration=False, rnd=False), map_location=str(gs.device))
        policy = runner.get_inference_policy(device=str(gs.device))
        print(f"[eval] checkpoint: {checkpoint}; terrain: {args.terrain}; control: {control}")
        with torch.inference_mode(), video_writer(video_path, args.record_fps) as writer:
            policy.reset()
            obs = env.reset()
            keyboard = None
            if args.vis:
                from .tools.keyboard import KeyboardCommand
                keyboard = KeyboardCommand(env)
                print("[eval] arrows=vx/wz, PgUp/PgDn=height, Space=stop, Backspace=reset, Enter=focus")
                print("[eval] J=restart selected jump, 1/2=JUMP_20/JUMP_40, K=random pose reset/recover (Backspace skips pose pool)")
                print("[eval] R=start viewer recording, press R again to stop and save before closing the window")
                if control == "manual":
                    print("[eval] L=drive; continuous simulation, use Backspace to reset")
                else:
                    print("[eval] special terrains own commands; keyboard driving is available on plane")
            step = 0
            frames = 0
            dt_ms = round(env.dt * 1000)
            while args.steps is None or step < args.steps:
                if args.vis and not env.scene.viewer.is_alive():
                    break
                if keyboard is not None:
                    if keyboard.update():
                        policy.reset()
                    env._update_observations()
                    obs = env.get_observations()
                obs, _, dones, _ = env.step(policy(obs))
                policy.reset(dones)
                step += 1
                # 控制周期是整数毫秒。按累计仿真时间采样，避免非整除帧率导致回放变速。
                if writer is not None and frames * 1000 < step * dt_ms * args.record_fps:
                    rgb, *_ = env.record_camera.render()
                    writer.append_data(rgb)
                    frames += 1
        summary = dict(checkpoint=str(checkpoint), terrain=terrain, control=control, steps=step, simulated_seconds=step * env.dt)
        if frames:
            summary["video"] = dict(path=str(video_path), fps=args.record_fps, frames=frames)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    finally:
        gs.destroy()


if __name__ == "__main__":
    main()
