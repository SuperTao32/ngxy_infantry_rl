"""命令重采样时可插入的跳跃输入；不创建独立场景或任务配额。"""

from assets.robot.ngxy_infantry_v1.limits import MAX_BASE_HEIGHT_M, MIN_BASE_HEIGHT_M, STANDING_HEIGHT_M

PHASE_NAMES = ("takeoff", "flight", "landing")
MODE_NAMES = ("JUMP_20", "JUMP_40")
MODE_HEIGHTS = (0.20, 0.40)
# 平地跳、跳台共用。只在构建默认配置时缩放，存档和课程使用实际权重。
JUMP_REWARD_SCALE = 0.30


def get_height_profile(*, standing_height_m=STANDING_HEIGHT_M):
    """平地跳和跳台共用的高度指令，按 base 到左右轮底的平均竖直距离定义。"""
    return {
        "approach_height_m": {  # 助跑高度，也是伸腿起点。
            "JUMP_20": standing_height_m,
            "JUMP_40": MIN_BASE_HEIGHT_M,
        },
        "extended_height_m": MAX_BASE_HEIGHT_M,  # 伸腿结束时的高度。
        "retracted_height_m": MIN_BASE_HEIGHT_M,  # 腾空收腿后的高度。
        "retract_duration_s": 0.10,
    }


def get_cfg():
    return {
        "probability": 0.0,
        "mode_probabilities": [0.3, 0.7],  # 平地随机跳跃，依次为 JUMP_20、JUMP_40。
        # 只用于跳台，依次为 JUMP_20、JUMP_40。前进指令 m/s → 伸腿时 base 距台阶前沿 m。
        "distance_tables": [
            [[0.0, 0.35], [0.8, 0.35], [1.0, 0.40], [2.0, 0.60], [3.0, 0.75]],
            [[0.0, 0.65], [1.5, 0.65], [2.0, 0.8], [3.0, 0.95]],
        ],
        "step_landing": {
            "margin_m": 0.02,
            "stable_time_s": 0.16,
            "max_vertical_speed_m_s": 0.35,
            "max_tilt_deg": 10.0,
            "approach_timeout_s": 8.0,
        },
        "jump_phase_durations_s": {"takeoff": 0.20, "flight": 0.40, "landing": 0.50},
        "jump_input_duration_s": [0.60, 0.80],
        "height_profile": get_height_profile(),
        # 取机身底面和两轮轮底中最低的一处，目标净空 = 档位高度 + 跨台余量。
        "base_bottom_offset_m": 0.04,  # 底面在 base_link 原点下方 4 cm，原点高 8 cm 时底面高 4 cm。
        "clearance_margin_m": 0.02,  # 两档共用，跳台过沿奖励也在此余量封顶。
        "jump_max_tilt_deg": 20.0,
        "takeoff_min_airborne_time_s": 0.06,  # 严格腾空资格，独立于时长奖励。
        "takeoff_min_wheel_clearance_m": 0.02,
        "landing_height_tolerance_m": 0.025,
        **get_reward_cfg(),
    }


def get_reward_cfg():
    """奖励形状参数、共享奖励及各阶段权重。"""
    config = {
        "base_height_excess_buffer_m": 0.03,  # 机身原点超过弹道目标 3 cm 后开始扣分。
        "retracted_leg_length_m": 0.15,  # 虚拟腿长收至 15 cm 及以下时该项满分。
        "flight_airtime_cap_s": 0.50,  # 首次连续双轮离地最多计分 0.5 s。
        "tilt_sigma": 0.04,  # 落地倾斜误差尺度。
        "lin_vel_sigma": 0.2,  # 前向速度跟踪误差，(m/s)²。
        "vertical_vel_sigma": 0.05,  # 落地竖直速度误差，(m/s)²。
        "ang_vel_sigma": 0.02,  # yaw 跟踪与落地 roll/pitch 角速度误差，(rad/s)²。
        # 除 death 外，以下基准权重统一乘 JUMP_REWARD_SCALE。只有非事件项在结算时再乘 dt。
        "reward_scales": {
            # 全程跟踪与姿态
            "tracking_lin_vel": 10.0,
            "tracking_ang_vel": 20.0,
            "base_balance": -10.0,
            "leg_symmetry": -20.0,  # 全跳跃周期的左右虚拟腿摆角差平方。
            "flight_leg_length_asymmetry": -1000.0,  # 首次腾空时两腿长度差的绝对值（m）。
            # 动作与接触约束
            "wheel_action_rate": -1.0,
            "leg_action_rate": -0.1,
            "airborne_wheel_vel": -0.05,
            "leg_extension_at_limit": -30.0,
            "base_contact": -150.0,
            # 起跳、腾空、落地
            # 分档权重按 MODE_NAMES 顺序排列，即 [JUMP_20, JUMP_40]。
            "takeoff_upward_velocity": [200.0, 300.0],  # 支撑期持续引导，达到参考起跳速度后封顶。
            "flight_airtime": 10.0,  
            "takeoff_velocity": [1500.0, 3000.0],  # 首次合格腾空按末次支撑高度计算速度平方上限。
            "flight_leg_retraction": [500.0, 500.0],  # 上升期按两侧轮底距离和虚拟腿长中的最低分结算。
            "flight_height_progress": [3600.0, 6000.0],  # 只奖励新增的有效净空，失稳时追回。
            "flight_height_excess": -50000.0,  # 只扣超过缓冲的机身峰值增量（m）。
            "landing_base_acceleration": -0.01,
            "landing_stability": 100.0,
            # 一次性结果
            "task_success": 10000.0,
            "task_failure": -500.0,  # 失败时按净空缺额结算一次。
            "death": -100.0,
        },
    }
    scales = config["reward_scales"]
    for name, weight in scales.items():
        if name == "death":
            continue
        if isinstance(weight, (list, tuple)):
            scales[name] = [v * JUMP_REWARD_SCALE for v in weight]
        else:
            scales[name] = weight * JUMP_REWARD_SCALE
    return config
