"""越障结果与各地形专属奖励；地形采样仍由 TerrainManager 负责。"""

from assets.robot.ngxy_infantry_v1.limits import MAX_BASE_HEIGHT_M, RESET_HEIGHT_M, STANDING_HEIGHT_M

from ...terrains.registry import JUMP_STEPS, TERRAIN_REGISTRY
from ..jump.config import JUMP_REWARD_SCALE, MODE_NAMES, get_height_profile

# stairs_down 对应当前 stairs；未列出的共享项继续继承 locomotion。
TERRAIN_REWARD_OVERRIDES = {
    "standing": {
        # 所有特殊地形的静止命令共用；未列出的权重实时继承 locomotion（含课程）。
        # "base_height": 0.0,
        # "height_gate": 0.0,
    },
    "stairs_up": {
        "stairs_up_wheel_support": 1.0,  # 双轮在台阶面承重时按新增最远进度计分，不乘 dt。
        "stairs_up_wheel_airborne": 1.0,  # 先有轮子支撑再双轮离地，每回合只奖励一次；不乘 dt。
        "stairs_up_leg_retraction": 10.0,  # 同一拍缩短较少侧的新增纪录（m），累计上限为一级台阶高度。
        "stairs_up_leg_backswing": 1.0,  # 入台后双腿同时后摆，按较小角度的新增纪录计分。
        "stairs_up_edge_clearance": 2.0,  # 双轮首次过沿后，按较小的轮底净空计分一次。
        "stairs_up_wheel_wall_force": -0.02,  # 双轮无地面支撑时，轮子撞压各级立面的法向力之和，N；按 dt 积分。
        "task_lateral": 0,
        "task_heading": 0,
        "base_contact": 0.0,
        "wheel_airborne": 0.0,
    },
    "stairs": {
        "stairs_down_landing_stability": -15.0,
        "wheel_airborne": 0.0,
        "base_contact": -100.0,
    },
    "slope_up": {},
    "slope_down": {},
    "square_wave": {
        "square_wave_wheel_wall_force": -0.1,  # 两轮与小台阶立面的法向力之和，N；按 dt 积分。
        "task_lateral": 0,
        "task_heading": 0,
        "wheel_airborne": 0.0,
    },
    "platform_ridge_down": {
        # 三项均按回合累计上限配置。两次落地独立计分，越过中间平台也可获得最终着地奖励。
        "platform_ridge_down_crest": 1.0,  # 双轮翻上窄脊，只奖励新增的最大进度。
        "platform_ridge_down_platform_landing": 1.0,  # 落到中间平台后保持双轮承重、稳定前进。
        "platform_ridge_down_ground_landing": 1.5,  # 最后一级下到地面后稳定前进。
        "task_lateral": 0,
        "task_heading": 0,
        "wheel_airborne": 0.0,
    },
    "platform_ridge_up": {
        "platform_ridge_up_wheel_support": 0.5,  # 双轮在平台或凸台顶面承重时按新增最远进度计分，不乘 dt。
        "platform_ridge_up_wheel_airborne": 0.5,  # 支撑后首次双轮离地；每回合一次，不乘 dt。
        "platform_ridge_up_leg_retraction": 10.0,  # 入台后的缩腿新纪录，上限为凸台高度；不乘 dt。
        "platform_ridge_up_wheel_wall_force": -0.01,  # 双轮无支撑时撞压外露立面的法向力，N；按 dt 积分。
        "task_lateral": 0,
        "task_heading": 0,
        "base_contact": 0.0,
        "wheel_airborne": 0.0,
    },
    "jump_step_20": {
        "step_edge_clearance": 10.0 * JUMP_REWARD_SCALE,  # 两轮首次过沿各占一半，按净空比例计分。
        "step_landing_depth": 10.0 * JUMP_REWARD_SCALE,  # 首次落台时落后轮的深入距离。
        "step_wall_collision": -10.0 * JUMP_REWARD_SCALE,  # 轮子或腿首次撞立面。
        "progress": 0.0,
        "success": 5.0,
        "failure": -10.0,
        "task_lateral": -0.0,
        "task_heading": -0.0,
    },
    "jump_step_40": {
        "step_edge_clearance": 10.0 * JUMP_REWARD_SCALE,
        "step_landing_depth": 10.0 * JUMP_REWARD_SCALE,
        "step_wall_collision": -10.0 * JUMP_REWARD_SCALE,
        "progress": 0.0,
        "success": 5.0,
        "failure": -10.0,
        "task_lateral": -0.0,
        "task_heading": -0.0,
    },
}


def get_cfg(*, standing_height_m=STANDING_HEIGHT_M, max_height_m=MAX_BASE_HEIGHT_M):
    config = {
        "standing_reward_scales": dict(TERRAIN_REWARD_OVERRIDES["standing"]),
        "step_landing_depth_m": 0.30,  # 首次触地时过沿 30 cm 得满分。
        "finish_distance_m": 0.3,  # 双轮越过几何终点后再前进的距离。
        "success_hold_s": 0.2,  # 双轮支撑、无机身接触且正立的连续时间。
        "max_tilt_deg": 30.0,   
        # 越障前原地调整，朝向和高度同时满足容差并保持一段时间才起步。
        "align_tolerance_deg": 8.0,
        "align_height_tolerance_m": 0.03,
        "align_hold_s": 0.1,
        "align_timeout_s": 2.0,
        "align_reward_scales": {
            "align_success": 2.0,  # 达到连续保持时间，发放一次。
            "align_time": -1.0,  # 按对齐秒数积分。
            "align_timeout": -5.0,  # 超时结束回合，单独扣一次。
        },
        "command_ranges": {
            "lin_vel_range": [1.5, 2.5],
            "ang_vel_range": [-0.1, 0.1],
            "base_height_range": [STANDING_HEIGHT_M, STANDING_HEIGHT_M + 0.06],
            "standing_probability": 0.0,  # None 跟随平地课程；越障只在 reset 抽停车回合。
        },
        "terrains": {
            name: {
                "reset": {
                    "distance_range_m": [0.7, 1.2],  # 基座到障碍起点的 x 向距离。
                    "yaw_range_deg": [-5.0, 5.0],  # 相对地块 +x 的朝向。
                    "base_height_m": RESET_HEIGHT_M,
                    "standing_tof_margin_m": 0.02,  # 停车出生时，前向 ToF 光心和落点距地形边缘的余量。
                },
                "commands": {},  # 只写该地形对 command_ranges 的覆盖项。
                "tracking_gate": {
                    "height_full_error": 0.05,
                    "height_zero_error": 0.10,
                    "attitude_full_angle_deg": 1.0,
                    "attitude_zero_angle_deg": 5.0,
                    "floor": 0.20,
                },
                # 非静止命令下，同名 locomotion 项覆盖全局权重；其余项作为越障附加奖励。
                "reward_scales": {
                    "progress": 2.0,
                    "success": 5.0,
                    "failure": -10.0,
                    "task_lateral": -1.0,  # 相对出生航向参考线的横向距离平方，m²。
                    "task_heading": -0.5,  # 与出生航向的偏差：1 - cos(yaw_error)。
                    **TERRAIN_REWARD_OVERRIDES.get(name, {}),
                },
            }
            for name in TERRAIN_REGISTRY
            if name != "plane"
        },
    }

    config["terrains"]["stairs"]["landing_stability"] = {
        "duration_s": 0.3,  # 首次触地下方地面起，独立于越障通关状态计时。
        "ang_vel_weight": 0.25,  # vz² + 系数 × (wx² + wy²)。
        "surface_tolerance_m": 0.08,  # 轮底与下方地面高度差的容差，仍须轮子有接触。
    }
    config["terrains"]["square_wave"]["wheel_wall_force"] = {
        "normal_x_min": 0.5,  # 接触单位法向的 |nx| 下限，包含入口棱边，排除顶部和侧面。
        "surface_tolerance_m": 0.01,  # 接触点距入口立面及高度范围的容差。
    }

    # 从对齐起就使用对应的伸腿起始高度
    approach = get_height_profile(standing_height_m=standing_height_m)["approach_height_m"]
    for name, mode, minimum_speed in zip(JUMP_STEPS, MODE_NAMES, (0.8, 1.5), strict=True):
        height = approach[mode]
        step = config["terrains"][name]
        step["reset"].update(distance_range_m=[3.0, 4.0], yaw_range_deg=[-2.0, 2.0])
        step["commands"].update(
            lin_vel_range=[minimum_speed, 3.0],
            ang_vel_range=[0.0, 0.0],
            base_height_range=[height, height],
            standing_probability=0.0,
        )

    # stairs_up 和 platform_ridge_up 专属
    for name in ("stairs_up", "platform_ridge_up"):
        config["terrains"][name]["wheel_wall_force"] = {
            "normal_x_min": 0.5,  # 立面接触单位法向的 |nx| 下限。
            "surface_tolerance_m": 0.01,  # 接触点距外露立面及其高度范围的容差，也用于台面支撑判定。
        }
        config["terrains"][name]["commands"].update(
            {
                "lin_vel_range": [1.5, 2.0],
                "ang_vel_range": [0.0, 0.0],
                "base_height_range": [max_height_m, max_height_m],
                "standing_probability": 0.25,  # 保持最高目标高度，抽到停车时整回合不给前进指令。
            }
        )
    stairs_up = config["terrains"]["stairs_up"]
    stairs_up["reset"]["distance_range_m"] = [0.7, 2.5]
    stairs_up["approach"] = {
        "wait_range_s": [0.0, 0.8],  # 高度和偏航达标后的额外等待。
        "no_wait_probability": 0.25,
        "direct_speed_probability": 0.5,  # 独立抽取直接给目标速度或逐档加速。
        "speed_increment_m_s": 0.5,
        "increment_interval_range_s": [0.1, 0.4],
    }
    stairs_up["traversal"] = {
        "backswing_target_deg": 20.0,
        "clearance_target_m": 0.02,
    }
    return config
