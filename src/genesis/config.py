"""环境配置入口：locomotion、机器人、PPO、课程与恢复/跳跃/越障组件。

env_cfg.recovery / jump / terrain_cross 分别配置恢复、跳跃和越障，不按任务划分环境。
"""

import math

from assets.robot.gas_spring import (
    GAS_SPRING_DAMPING,
    GAS_SPRING_JOINT_NAMES,
    GAS_SPRING_MAX_COMPRESSION,
    GAS_SPRING_PRELOAD_FORCE,
    GAS_SPRING_QUADRATIC_STIFFNESS,
    GAS_SPRING_STIFFNESS,
)
from assets.robot.ngxy_infantry_v1.limits import (
    MAX_BASE_HEIGHT_M,
    MAX_MOTOR_SEPARATION_RAD,
    MIN_BASE_HEIGHT_M,
    RESET_HEIGHT_M,
    STANDING_HEIGHT_M,
)

from .robust.randomization_config import default_randomization_cfg
from .sensors.tof import default_tof_cfg
from .terrains import default_terrain_cfg
from .tasks.recovery.config import NGXY_RESET_POSE_FILES, get_cfg as get_recovery_cfg
from .tasks.jump.config import get_cfg as get_jump_cfg
from .tasks.terrain_cross.config import get_cfg as get_terrain_cross_cfg

FRAMEWORK = "ngxy_infantry_v1"
DEFAULT_MAX_ITERATIONS = 15000
HIGH_BASE_HEIGHT_M = 0.24
WHEEL_REDUCTION_RATIO = 13.72
USE_TOF = False  # 建场时预留观测通道，越障阶段开始输入测距。


def get_train_cfg(exp_name: str) -> dict:
    """单策略 actor/critic 网络、PPO 更新参数和运行记录设置。"""
    model = {
        "class_name": "RNNModel",
        "hidden_dims": (512, 256, 128),
        "activation": "elu",
        "obs_normalization": True,
        "rnn_type": "gru",
        "rnn_hidden_dim": 512,
        "rnn_num_layers": 1,
    }
    return {
        # actor 与 critic 使用相同网络结构，各自维护独立状态。
        "actor": {
            **model,
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
            },
        },
        "critic": dict(model),
        "obs_groups": {"actor": ["policy"], "critic": ["critic"]},
        # PPO 更新。
        "algorithm": {
            "class_name": "PPO",
            "clip_param": 0.2,
            "desired_kl": 0.01,
            "entropy_coef": 0.01,
            "gamma": 0.99,
            "lam": 0.95,
            "learning_rate": 1e-3,
            "max_grad_norm": 1.0,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "schedule": "adaptive",
            "use_clipped_value_loss": True,
            "value_loss_coef": 1.0,
        },
        # 每轮每个环境采集的控制步数。
        "num_steps_per_env": 24,
        "max_iterations": DEFAULT_MAX_ITERATIONS,
        "seed": 42,
        "clip_actions": None,
        "stage_terrain_build": True,  # 只构建当前正权重地形，类型变化时在 PPO 轮间重建场景。
        # 日志与 checkpoint。
        "experiment_name": exp_name,
        "run_name": exp_name,
        "save_interval": 500,
        "logger": "tensorboard",
        "upload_model": False,
    }


def get_env_cfg() -> dict:
    """机器人、控制、重置和终止参数。"""
    return {
        # 机器人模型、自由度与关节命名。
        "num_actions": 6,
        "num_joints": 4,
        "num_wheels": 2,
        # "robot_mjcf": "assets/robot/wheelbipeV14_2/mjcf/wheelbipeV14_2.xml",
        # "robot_mjcf": "assets/robot/ngxy_infantry_v1/mjcf/model.xml",
        "robot_mjcf": "assets/robot/ngxy_infantry_v1/mjcf/model_no_gimbal.xml",
        "default_joint_pos": {
            "left_front1_joint": 0.0,
            "right_front1_joint": 0.0,
            "left_rear1_joint": 0.0,
            "right_rear1_joint": 0.0,
        },
        # 动作顺序也是 actor 输出顺序，修改后旧 checkpoint 不再兼容。
        "joint_names": [
            "left_front1_joint",
            "left_rear1_joint",
            "right_front1_joint",
            "right_rear1_joint",
        ],
        "leg_front_joint_names": ["left_front1_joint", "right_front1_joint"],
        "leg_rear_joint_names": ["left_rear1_joint", "right_rear1_joint"],
        "wheel_names": ["left_wheel_joint", "right_wheel_joint"],
        "wheel_link_names": ["left_wheel_link", "right_wheel_link"],
        "spring_names": list(GAS_SPRING_JOINT_NAMES),
        "base_link_name": "base_link",
        # 机器人几何与物理参数。
        "wheel_radius": 0.065,
        "gravity_magnitude": 9.81,
        # 虚拟腿仅作为观测和诊断；站立目标使用平地上的实际 base z。
        "leg_upper_link_length": 0.21,
        "leg_lower_link_length": 0.2542,
        "upper_links_min_angle": math.pi - MAX_MOTOR_SEPARATION_RAD,
        # 气弹簧：用 0.054 m 减去沿伸长方向的位移得到压缩行程，由行程计算力。
        "gas_spring_preload_force": GAS_SPRING_PRELOAD_FORCE,
        "gas_spring_stiffness": GAS_SPRING_STIFFNESS,
        "gas_spring_quadratic_stiffness": GAS_SPRING_QUADRATIC_STIFFNESS,
        "gas_spring_damping": GAS_SPRING_DAMPING,
        "gas_spring_max_compression": GAS_SPRING_MAX_COMPRESSION,
        # 电机参数与动作映射。
        "joint_kp": 50.0,
        "joint_kd": 2.0,
        "wheel_kd": 0.3,
        "joint_force_limit": 40.0,
        "wheel_force_limit": 0.33 * WHEEL_REDUCTION_RATIO,
        # 力矩和转速均为关节输出轴参数。
        "joint_dc_motor": {"torque_scale": 1.0, "stall_torque_nm": 40.0, "no_load_speed_rpm": 160},
        "wheel_dc_motor": {"torque_scale": 1.0, "stall_torque_nm": 0.33 * WHEEL_REDUCTION_RATIO, "no_load_speed_rpm": 9400 / WHEEL_REDUCTION_RATIO},
        # 执行器纯延迟（秒），填写独立辨识得到的 tau_ref 到 tau_fdb 延迟。
        "joint_actuator_delay_s": 0.002,
        "wheel_actuator_delay_s": 0.0,
        # 纯延迟之后的一阶时间常数（秒）。
        "joint_torque_time_constant_s": 0.012,
        "wheel_torque_time_constant_s": 0.0036,
        "joint_pos_scale": 0.25,
        "wheel_vel_scale": 30.0,
        # Actor 发布到低层读取整条动作的延迟，单位为 1 ms 底层控制拍。
        "simulate_action_latency": True,
        "action_delay_substeps": [1, 3],
        # 当前阶段参与训练的类型预建各等级；类型随课程切换，等级按成功率升降。
        "terrain": {
            **default_terrain_cfg("mixture"),
            "curriculum": {"enabled": True, "min_completed": 100, "promote_threshold": 0.95, "demote_threshold": 0.1},
            "tiles": [
                {"preset": "plane", "difficulty": 0, "weight": 1.0},
                {"preset": "slope_up", "difficulty": 0, "weight": 0.0},
                {"preset": "slope_down", "difficulty": 0, "weight": 0.0},
                {"preset": "square_wave", "difficulty": 0, "weight": 0.0},
                {"preset": "stairs", "difficulty": 0, "weight": 0.0},
                {"preset": "stairs_up", "difficulty": 0, "weight": 0.0},
                {"preset": "jump_step_20", "difficulty": 0, "weight": 0.0},
                {"preset": "jump_step_40", "difficulty": 0, "weight": 0.0},
                {"preset": "platform_ridge_down", "difficulty": 0, "weight": 0.0},
                {"preset": "platform_ridge_up", "difficulty": 0, "weight": 0.0},
            ],
        },
        "randomization": default_randomization_cfg(dynamics_enabled=True, sensors_enabled=True),
        # 接触判定阈值；基座与腿部共用 base_contact 阈值、奖励和终止计时。
        "wheel_contact_force_threshold": 1.0,
        "base_contact_force_threshold": 1.0,
        # 回合、命令重采样与终止默认值；可由课程调整。
        "episode_length_s": 48.0,
        "resampling_time_s": 8.0,
        # 连续超限一段时间才终止，给策略留下恢复窗口。
        "termination_if_roll_greater_than": 60.0,
        "termination_if_pitch_greater_than": 60.0,
        "tilt_termination_duration_s": 3.20,
        "base_contact_termination_duration_s": 3.20,
        # 默认重置范围；可由课程调整。恢复姿态沿用出生点，按参考高度叠加快照高度差。
        # 普通复位沿用电机零位，其余关节默认归零。日常站立指令独立配置。
        "standing_height_m": STANDING_HEIGHT_M,
        "reset_height_m": RESET_HEIGHT_M,
        "base_init_pos_range": [[0.0, 0.0], [0.0, 0.0], [RESET_HEIGHT_M, RESET_HEIGHT_M]],
        "base_init_rpy_offset_range_deg": [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        "base_init_lin_vel_range": [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        "base_init_ang_vel_range": [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        "control_dt": 0.01,  # 策略周期，默认每 10 个 1 ms 底层拍发布一次动作。
        "recovery": get_recovery_cfg(standing_height_m=STANDING_HEIGHT_M, reset_height_m=RESET_HEIGHT_M, pose_sources=NGXY_RESET_POSE_FILES),
        "jump": get_jump_cfg(),
        "terrain_cross": get_terrain_cross_cfg(standing_height_m=STANDING_HEIGHT_M, max_height_m=MAX_BASE_HEIGHT_M),
    }


def get_obs_cfg() -> dict:
    """传感器和观测预处理，actor 使用可在真机获取的观测。"""
    return {
        # 训练时逐环境、逐控制拍采样 actor 观测延迟，单位为物理子步，含上下界。
        "random_delay": True,
        "obs_delay_substeps": (1, 2),
        "imu": {
            "link_name": "base_link",
            "pos_offset": [0.0, 0.0, 0.0],
        },
        # actor 包含 6D actions、5D 命令（运动目标与两维 jump 模式）及 4D 跳跃阶段编码。
        # 配置 ToF 输入后固定保留测距通道，课程开启前输入全零。
        "tof": default_tof_cfg(
            enabled=USE_TOF,
            include_in_observation=USE_TOF,
            mount_z_offset_m=0.15,  # 新模型底板相对基座原点高约 0.15 m。
            history_frames=1,
            update_hz=50.0,  # ToF 更新频率；历史仅在新测距帧到来时推进。
            max_range_m=1.0,  # 测距量程，单位 m；独立于观测缩放参考距离。
            # 观测 = clamp(距离 / 参考距离, 0, 1)，单位 m。
            forward_reference_distance_m=1.0,
            downward_reference_distance_m=0.25,
        ),
        # 机身底部/前侧/后侧接触及对应法向力固定加入 critic，共 6D。
        "base_contact_force_clip_n": 500.0,  # 每个分区的法向合力上限，单位 N。
    }


def get_command_cfg() -> dict:
    return {
        "num_commands": 3,
        "lin_vel_range": [-3.0, 3.0],
        "ang_vel_range": [-5.0, 5.0],
        "base_height_range": [MIN_BASE_HEIGHT_M, MAX_BASE_HEIGHT_M],
        "standing_probability": 0.1,
        "high_speed_ang_vel": {
            "lin_vel_threshold": 1.5,
            "max_abs_ang_vel": 2.0,
        },
        "high_base_height_velocity_limits": {
            "base_height_threshold": HIGH_BASE_HEIGHT_M,
            "max_abs_lin_vel": 2.0,
            "max_abs_ang_vel": 3.0,
        },
    }


def get_reward_cfg() -> dict:
    return {
        "tracking_sigma": 0.25,
        "standing_tracking_sigma": 0.25,
        "standing_lin_vel_threshold": 0.02,
        "standing_ang_vel_threshold": 0.02,
        "standing_drift_deadband": 0.01,
        "tracking_gate": {
            "height_full_error": 0.03,
            "height_zero_error": 0.05,
            "attitude_full_angle_deg": 5.0,
            "attitude_zero_angle_deg": 10.0,
            "floor": 0.3,
        },
        # 关节和轮子按各自的加速度尺度检测抖动，None 表示关闭。
        "acceleration_gate": {
            "time_constant_s": 0.10,
            "joint_scale_rad_s2": 80.0,
            "wheel_scale_rad_s2": 200.0,
        },
        "reward_scales": {
            "tracking_lin_vel": -1.0,
            "tracking_ang_vel": -1.0,
            "standing_drift": 0.0,
            "gated_tracking_lin_vel": 2.0,
            "gated_tracking_ang_vel": 2.0,
            "base_balance": -5.0,
            "leg_symmetry": -5.0,
            "leg_symmetry_bonus": 1.0,
            "base_height": -10.0,
            "height_gate": 4.0,
            "joint_vel": -0.01,
            "dof_acc": -1.0e-6,
            "ang_vel_xy": -0.05,
            "joint_torque_rate": -0.5,
            "wheel_torque_rate": -1.0,
            "leg_torque_limits": 0.0,
            "wheel_action_rate": -1.2,
            "leg_action_rate": -0.3,
            "wheel_action_acc": -1.0,
            "leg_action_acc": -0.3,
            "wheel_airborne": -10.0,
            "airborne_wheel_vel": -0.01,
            "base_contact": -10.0,
            "alive": 5.0,
            "death": -100.0,
        },
    }


def get_curriculum_cfg() -> dict:
    return {
        "enabled": True,
        "stages": [
            {
                "name": "stand",
                "start_iteration": 0,
                "targets": {
                    # 概率为 0 时关闭；后续课程阶段可覆盖，不需要单独 enabled 开关。
                    "recovery": {"probability": 0.0},
                    "jump": {"probability": 0.0},
                    "tof": {"enabled": False},
                    "terrain_weights": {"plane": 1.0},  # 未列出的地形权重为 0，先学平地。
                    "reset_ranges": {
                        "base_init_pos_range": [[0.0, 0.0], [0.0, 0.0], [RESET_HEIGHT_M, RESET_HEIGHT_M]],
                        "base_init_rpy_offset_range_deg": [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
                        "base_init_lin_vel_range": [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
                        "base_init_ang_vel_range": [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
                    },
                    "command_ranges": {
                        "standing_probability": 1.0,
                        "lin_vel_range": [0.0, 0.0],
                        "ang_vel_range": [0.0, 0.0],
                        "base_height_range": [MIN_BASE_HEIGHT_M, MIN_BASE_HEIGHT_M],
                    },
                    "domain_rand": {
                        "strength": 0.0,
                    },
                    "sensor_noise": {
                        "strength": 0.0,
                    },
                    "wheel_slip": {
                        "strength": 0.0,
                    },
                },
            },
            {
                "name": "locomotion",
                "start_iteration": 500,
                "targets": {
                    "standing_reward": {
                        "tracking_sigma": 0.1,
                    },
                    "reset_ranges": {
                        "base_init_pos_range": [[0.0, 0.0], [0.0, 0.0], [RESET_HEIGHT_M, RESET_HEIGHT_M]],
                        "base_init_rpy_offset_range_deg": [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
                        "base_init_lin_vel_range": [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
                        "base_init_ang_vel_range": [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
                    },
                    "command_ranges": {
                        "standing_probability": 0.1,
                        "lin_vel_range": [-1.2, 1.2],
                        "ang_vel_range": [-2.0, 2.0],
                        "base_height_range": [MIN_BASE_HEIGHT_M, HIGH_BASE_HEIGHT_M],
                    },
                    "tracking_gate": {
                        "attitude_full_angle_deg": 2.0,
                        "attitude_zero_angle_deg": 4.0,
                        "floor": 0.05,
                    },
                    "reward_scales": {
                        "standing_drift": -2.0,
                        "leg_symmetry": -10.0,
                        "base_balance": -20.0,
                    },
                },
            },
            {
                "name": "locomotion2",
                "start_iteration": 1000,
                "targets": {
                    "standing_reward": {
                        "tracking_sigma": 0.05,
                    },
                    "command_ranges": {
                        "standing_probability": 0.25,
                        "lin_vel_range": [-3.2, 3.2],
                        "ang_vel_range": [-3.0, 3.0],
                        "base_height_range": [MIN_BASE_HEIGHT_M, MAX_BASE_HEIGHT_M],
                    },
                    "tracking_gate": {
                        "height_full_error": 0.03,
                        "height_zero_error": 0.05,
                        "floor": 0.05,
                    },
                    "reward_scales": {
                        "standing_drift": -3.0,
                        "tracking_lin_vel": -5.0,
                        "tracking_ang_vel": -5.0,
                        "gated_tracking_lin_vel": 3.0,
                        "gated_tracking_ang_vel": 5.0,
                    },
                    "domain_rand": {
                        "strength": 0.1,
                    },
                    "sensor_noise": {
                        "strength": 0.1,
                    },
                    "wheel_slip": {
                        "strength": 0.1,
                    },
                },
            },
            {
                "name": "locomotion3",
                "start_iteration": 2000,
                "targets": {
                    "recovery": {"probability": 0.20},
                    "standing_reward": {
                        "tracking_sigma": 0.02,
                    },
                    "tracking_gate": {
                        "height_full_error": 0.02,
                        "height_zero_error": 0.04,
                        "attitude_full_angle_deg": 1.0,
                        "attitude_zero_angle_deg": 3.0,
                        "floor": 0.05,
                    },
                    "reward_scales": {
                        "wheel_action_rate": -2.0,
                        "leg_action_rate": -0.5,
                        "base_balance": -15.0,
                        "base_contact": -15.0,
                    },
                    "domain_rand": {
                        "strength": 0.2,
                    },
                    "sensor_noise": {
                        "strength": 0.2,
                    },
                    "wheel_slip": {
                        "strength": 0.2,
                    },
                },
            },
            {
                "name": "rand1",
                "start_iteration": 3500,
                "targets": {
                    "recovery": {"probability": 0.30},
                    "tracking_gate": {
                        "height_full_error": 0.01,
                        "height_zero_error": 0.03,
                        "attitude_full_angle_deg": 0.5,
                        "attitude_zero_angle_deg": 2.0,
                        "floor": 0.05,
                    },
                    "reward_scales": {
                        "standing_drift": -10.0,
                    },
                    "domain_rand": {
                        "strength": 0.4,
                    },
                    "sensor_noise": {
                        "strength": 0.4,
                    },
                    "wheel_slip": {
                        "strength": 0.4,
                    },
                },
            },
            {
                "name": "rand2",
                "start_iteration": 4500,
                "targets": {
                    "recovery": {"probability": 0.30},
                    "tracking_gate": {
                        "height_full_error": 0.01,
                        "height_zero_error": 0.03,
                        "attitude_full_angle_deg": 0.5,
                        "attitude_zero_angle_deg": 2.0,
                        "floor": 0.05,
                    },
                    "reward_scales": {
                        "standing_drift": -10.0,
                    },
                    "domain_rand": {
                        "strength": 0.6,
                    },
                    "sensor_noise": {
                        "strength": 0.6,
                    },
                    "wheel_slip": {
                        "strength": 0.6,
                    },
                },
            },
            {
                "name": "terrain_cross",
                "start_iteration": 6000,
                "targets": {
                    "tof": {"enabled": USE_TOF},
                    "terrain_weights": {
                        "plane": 0.6,
                        "stairs": 0.05,
                        "stairs_up": 0.1,
                        "slope_down": 0.05,
                        "slope_up": 0.1,
                        "platform_ridge_down": 0.1,
                    },
                    "domain_rand": {
                        "strength": 0.8,
                    },
                    "sensor_noise": {
                        "strength": 0.8,
                    },
                    "wheel_slip": {
                        "strength": 0.8,
                    },
                },
            },
            {
                "name": "jump",
                "start_iteration": 8000,
                "targets": {
                    "jump": {"probability": 0.25},
                },
            },
            {
                "name": "jump_steps",
                "start_iteration": 10000,
                "targets": {
                    # 继承普通越障权重与平地跳跃概率，单独分配两种跳台。
                    "terrain_weights": {
                        "plane": 0.55,
                        "stairs": 0.05,
                        "stairs_up": 0.05,
                        "slope_up": 0.05,
                        "slope_down": 0.05,
                        "platform_ridge_up": 0.05,
                        "platform_ridge_down": 0.1,
                        "jump_step_20": 0.05,
                        "jump_step_40": 0.05,
                    },
                },
            },
            # {
            #     "name": "terrain_cross",
            #     "start_iteration": 8000,
            #     "targets": {
            #         "tof": {"enabled": True},
            #         "terrain_weights": {"plane": 0.6, "stairs": 0.1, "slope_down": 0.1, "slope_up": 0.1, "square_wave": 0.1},
            #     },
            # },
            # {
            #     "name": "terrain_cross_2",
            #     "start_iteration": 8500,
            #     "targets": {
            #         "tof": {"enabled": True},
            #         "terrain_weights": {
            #             "plane": 0.6,
            #             "stairs": 0.05,
            #             "stairs_up": 0.1,
            #             "slope_down": 0.05,
            #             "slope_up": 0.1,
            #             "square_wave": 0.0,
            #             "platform_ridge_down": 0.1,
            #         },
            #     },
            # },
            # {
            #     "name": "terrain_cross_3",
            #     "start_iteration": 9000,
            #     "targets": {
            #         "tof": {"enabled": True},
            #         "terrain_weights": {
            #             "plane": 0.55,
            #             "stairs": 0.05,
            #             "stairs_up": 0.1,
            #             "slope_down": 0.05,
            #             "slope_up": 0.1,
            #             "platform_ridge_down": 0.1,
            #             "platform_ridge_up": 0.05,
            #             "square_wave": 0.0,
            #         },
            #     },
            # },
        ],
    }


def get_cfgs(exp_name):
    return {
        "framework": FRAMEWORK,
        "env_cfg": get_env_cfg(),
        "obs_cfg": get_obs_cfg(),
        "reward_cfg": get_reward_cfg(),
        "command_cfg": get_command_cfg(),
        "curriculum_cfg": get_curriculum_cfg(),
        "train_cfg": get_train_cfg(exp_name),
    }


def env_kwargs(configs):
    """提取环境构造参数；PPO 的采样步数等训练参数由入口单独传入。"""
    return {key: configs[key] for key in ("env_cfg", "obs_cfg", "reward_cfg", "command_cfg", "curriculum_cfg")}
