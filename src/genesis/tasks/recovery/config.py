"""reset 后从初始姿态恢复的配置；不分配独立训练环境。"""

from .reset_pose import load_reset_pose_pool

# 相对 tasks/recovery/reset_pos/ 的显式清单，可改成单个文件或绝对路径。
RESET_POSE_FILES = (
    "pose_leg_bb.json",
    "pose_leg_bf.json",
    "pose_leg_fb.json",
    "pose_leg_ff.json",
)
NGXY_RESET_POSE_FILES = (
    "ngxy_infantry_v1/pose_leg_bb.json",
    "ngxy_infantry_v1/pose_leg_bf.json",
    "ngxy_infantry_v1/pose_leg_fb.json",
    "ngxy_infantry_v1/pose_leg_ff.json",
)


def get_reset_pos_cfg(sources=None, *, probability=0.0, reference_height_m=0.22):
    return {
        "pose_pool": load_reset_pose_pool(RESET_POSE_FILES if sources is None else sources),
        "probability": probability,  # 每个待 reset 环境独立决定；未命中时使用 env 默认复位姿态。
        # reset_ranges 的高度等于复位参考高度时，保留快照位置。
        "reference_base_pos": [0.0, 0.0, reference_height_m],
        "clearance_m": 1e-4,  # 只向上修正穿地；None 关闭几何校正。
    }


def get_cfg(*, standing_height_m=0.22, reset_height_m=None, pose_sources=None):
    if reset_height_m is None:
        reset_height_m = standing_height_m
    return {
        "reset_pos": get_reset_pos_cfg(pose_sources, reference_height_m=reset_height_m),
        "max_duration_s": 5.0,
        "stand_up": {
            "height": standing_height_m,
            "height_tolerance": 0.025,
            "max_tilt_deg": 5.0,
            "max_leg_angle_deg": 10.0,
            "max_lin_vel": 0.2,
            "max_ang_vel": 0.2,
            "hold_time_s": 0.01,
        },
        "reward_scales": {
            "height": -10.0,
            "balance": -50.0,
            "leg_angle": 1.0,
            "speed": 10.0,
            # "stand_up_wheel_push": 0.0,
            # "wheel_ground_distance": 0.0,
            "tracking_lin_vel": -10.0,
            "tracking_ang_vel": -10.0,
            "leg_action_rate": -5.0,
            "wheel_action_rate": -10.0,
            "leg_action_acc": -0.05,
            "wheel_action_acc": -0.5,
            "oscillation": -10.0,  
            "leg_symmetry": -5.0,
            "wheel_airborne": -5.0,
            "airborne_wheel_vel": -0.02,
            "base_contact": -10.0,
            "joint_vel": -0.05,
            "dof_acc": -1.0e-6,
            "ang_vel_xy": -0.05,
            "joint_torque_rate": -0.5,
            "wheel_torque_rate": -1.0,
            "leg_torque_limits": 0.0,
            "success": 50.0,
            "failure": -50.0,
        },
        "stand_up_height_reference_m": standing_height_m,
        "stand_up_wheel_push_force_reference_n": 250.0,
        "leg_angle_tolerance_deg": 10.0,
        "leg_angle_sigma": 0.5,
    }
