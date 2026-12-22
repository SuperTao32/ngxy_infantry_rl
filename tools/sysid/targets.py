"""悬空辨识对象、轴顺序和默认文件位置。"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "assets/robot/ngxy_infantry_v1/mjcf"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

LEG_CHANNELS = ("front", "rear")
WHEEL_CHANNELS = ("left", "right")
TARGET_CHANNELS = {"left_leg": LEG_CHANNELS, "right_leg": LEG_CHANNELS, "wheels": WHEEL_CHANNELS}
TARGETS = tuple(TARGET_CHANNELS)
SINGLE_MOTOR_FIELDS = ("timestamp", "tau_ref", "q_fdb", "dq_fdb", "tau_fdb")


def channels_for(target):
    try:
        return TARGET_CHANNELS[target]
    except KeyError as exc:
        raise ValueError(f"target 须为 {', '.join(TARGETS)} 之一") from exc


def reference_columns(target):
    prefix = "ref_dq" if target == "wheels" else "ref_q"
    return tuple(f"{prefix}_{channel}" for channel in channels_for(target))


def active_joints(target):
    channels = channels_for(target)
    if target == "wheels":
        return {channel: f"{channel}_wheel_joint" for channel in channels}
    side = target.removesuffix("_leg")
    return {channel: f"{side}_{channel}1_joint" for channel in channels}


def drive_actuators(target):
    return {channel: f"{joint}_ctrl" for channel, joint in active_joints(target).items()}
