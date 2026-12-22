"""放置一台 Genesis 机器人并刷新静止姿态对应的策略观测。"""

from collections.abc import Mapping
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
import torch
from genesis.utils.geom import inv_quat, quat_to_xyz, transform_by_quat, xyz_to_quat

from src.genesis.tasks.recovery.config import get_reset_pos_cfg
from src.genesis.tasks.recovery.reset_sampling import RecoveryResetSampler
from src.genesis.utils.kinematics import compute_leg_angle, compute_leg_length


RPY_FIELDS = ("roll_deg", "pitch_deg", "yaw_deg")
LEG_FIELDS = (
    ("left_leg_length_m", "left_leg_angle_deg"),
    ("right_leg_length_m", "right_leg_angle_deg"),
)
POSE_FIELDS = (*RPY_FIELDS, "height_m", *(field for leg in LEG_FIELDS for field in leg))


class _LegClosure:
    """用同一 MJCF 的等式约束求解从动关节，保留给定电机角和轮轴角。"""

    def __init__(self, filename, coordinates, motor_names, wheel_names):
        self.model = mujoco.MjModel.from_xml_path(str(filename))
        self.model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        self.data = mujoco.MjData(self.model)
        model_joints = [self.model.joint(name).id for name in coordinates]
        self.genesis_qpos = list(coordinates.values())
        self.model_qpos = self.model.jnt_qposadr[model_joints]
        motors = [self.model.joint(name).id for name in motor_names]
        self.motor_qpos = self.model.jnt_qposadr[motors]
        self.motor_lower, self.motor_upper = self._limits(motors)
        driven = set((*motor_names, *wheel_names))
        passive = [joint for name, joint in zip(coordinates, model_joints) if name not in driven]
        self.passive_qpos = self.model.jnt_qposadr[passive]
        self.lower, self.upper = self._limits(passive)

    def _limits(self, joints):
        limited = self.model.jnt_limited[joints]
        lower = np.where(limited, self.model.jnt_range[joints, 0], -np.inf)
        upper = np.where(limited, self.model.jnt_range[joints, 1], np.inf)
        return lower, upper

    def _residual(self, angles):
        self.data.qpos[self.passive_qpos] = angles
        mujoco.mj_fwdPosition(self.model, self.data)
        return self.data.efc_pos[self.data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY]

    def solve(self, positions):
        self.data.qpos[self.model_qpos] = positions[self.genesis_qpos]
        motors = self.data.qpos[self.motor_qpos]
        if ((motors < self.motor_lower - 1e-6) | (motors > self.motor_upper + 1e-6)).any():
            raise ValueError("The leg pose exceeds the model's motor joint limits.")
        initial = np.clip(self.data.qpos[self.passive_qpos], self.lower, self.upper)
        residual = self._residual(initial)
        if initial.size and np.max(np.abs(residual), initial=0.0) > 1e-6:
            # 有些装配初态贴着限位，第一步的误差下降很小。用坐标和梯度收敛条件继续求解。
            result = least_squares(self._residual, initial, bounds=(self.lower, self.upper), ftol=None, xtol=1e-10, gtol=1e-10)
            self.data.qpos[self.passive_qpos] = result.x
            residual = result.fun
        error = np.max(np.abs(residual), initial=0.0)
        if not math.isfinite(error) or error > 0.0002:
            raise ValueError(f"The leg linkage cannot close at this pose (error {error:.2g} m). Reduce the leg length or angle.")
        positions[self.genesis_qpos] = self.data.qpos[self.model_qpos]


class ActorProbePose:
    def __init__(self, env):
        if env.num_envs != 1:
            raise ValueError("ActorProbePose requires one robot")
        self.env = env
        self.upper = env.leg_upper_link_length
        self.lower = env.leg_lower_link_length
        self.min_leg_length = math.sqrt(max(0.0, self.lower**2 - self.upper**2))
        self.max_leg_length = env.max_leg_length
        self.imu_link = env.robot.get_link(env.imu_cfg.get("link_name", "base_link"))
        coordinates = {joint.name: joint.qs_idx_local[0] for joint in env.robot.joints if joint.n_qs == 1}
        if env.robot.n_qs != 7 + len(coordinates) or list(env.robot.joints[0].qs_idx_local) != list(range(7)):
            raise ValueError("Pose editing requires a floating base followed by scalar joints.")
        motor_names = env.env_cfg["joint_names"]
        self.leg_coordinates = [
            (coordinates[motor_names[front]], coordinates[motor_names[rear]])
            for front, rear in zip(env.leg_front_joint_indices, env.leg_rear_joint_indices)
        ]
        self.closure = _LegClosure(env.robot.morph.file, coordinates, motor_names, env.env_cfg["wheel_names"])

    def reset(self, template: Path | None = None) -> None:
        """复用训练的完整姿态复位和离地校正，再刷新静止观测。"""
        env = self.env
        if template is None:
            env.reset(recovery=False)
        else:
            try:
                config = get_reset_pos_cfg(template, reference_height_m=env.standing_height_m)
                sampler = RecoveryResetSampler(env, config)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Cannot load {template.stem}: {exc}") from exc
            original = env.recovery.reset_sampler
            env.recovery.reset_sampler = sampler
            try:
                # 单模板池由 reset 强制使用，原 checkpoint 的姿态池在这次复位后恢复。
                env.reset(recovery=True)
            finally:
                env.recovery.reset_sampler = original
        self.apply({})

    def read(self) -> dict[str, float]:
        """读取当前实际姿态，机身高度以原点处地形表面为参考。"""
        env = self.env
        values = dict(zip(RPY_FIELDS, env.base_euler[0].tolist()))
        values["height_m"] = env.base_height.item()
        for (length_key, angle_key), length, angle in zip(LEG_FIELDS, env.leg_length[0].tolist(), env.leg_angle[0].tolist()):
            values[length_key] = length
            values[angle_key] = math.degrees(angle)
        return values

    def apply(self, values: Mapping[str, float]) -> None:
        """应用部分或完整姿态并刷新观测，保留指令和时钟，清空动作历史。"""
        unknown = values.keys() - set(POSE_FIELDS)
        if unknown:
            raise ValueError(f"Unknown pose fields {', '.join(sorted(unknown))}.")
        edits = {key: float(value) for key, value in values.items()}
        if not all(map(math.isfinite, edits.values())):
            raise ValueError("Pose values must be finite.")
        env = self.env
        qpos = env.robot.get_qpos().clone()
        if any(key in edits for key in RPY_FIELDS):
            rpy = [math.remainder(edits.get(key, current), 360.0) for key, current in zip(RPY_FIELDS, env.base_euler[0].tolist())]
            qpos[0, 3:7] = xyz_to_quat(qpos.new_tensor(rpy), rpy=True, degrees=True)
        if "height_m" in edits:
            qpos[0, 2] += edits["height_m"] - env.base_height.item()
        if any(key in edits for leg in LEG_FIELDS for key in leg):
            positions = qpos[0].cpu().double().numpy()
            if self._edit_legs(positions, edits):
                self.closure.solve(positions)
                qpos[0].copy_(qpos.new_tensor(positions))
        if not torch.isfinite(qpos).all():
            raise ValueError("Pose values exceed the simulator's numeric range.")

        # 约束求解和输入校验通过后才修改仿真。在当前场景时间重新计算 link 和 geom 位姿。
        env.robot.set_qpos(qpos, zero_velocity=True)
        self._refresh_observations()

    def _edit_legs(self, positions, edits):
        updated = False
        for (length_key, angle_key), (front, rear) in zip(LEG_FIELDS, self.leg_coordinates):
            if length_key not in edits and angle_key not in edits:
                continue
            mean = (positions[front] + positions[rear]) * 0.5
            separation = positions[front] - positions[rear]
            if angle_key in edits:
                angle = math.radians(math.remainder(edits[angle_key], 360.0))
                mean += math.remainder(angle - mean, math.tau)
            if length_key in edits:
                length = edits[length_key]
                if not self.min_leg_length - 1e-6 <= length <= self.max_leg_length + 1e-6:
                    label = "Left leg length" if length_key.startswith("left") else "Right leg length"
                    raise ValueError(f"{label} must be between {self.min_leg_length:.5f} and {self.max_leg_length:.5f} m.")
                length = min(max(length, self.min_leg_length), self.max_leg_length)
                # 求训练观测中虚拟腿前向几何的逆，保留当前前后电机的相对分支。
                if length == 0.0 or length**2 <= self.upper**2 - self.lower**2:
                    sin_half = length / self.upper
                else:
                    sin_half = (length**2 + self.upper**2 - self.lower**2) / (2.0 * length * self.upper)
                wrapped = math.remainder(separation, math.tau)
                sign = -1.0 if wrapped < -1e-5 else 1.0
                separation += sign * 2.0 * math.asin(min(max(sin_half, 0.0), 1.0)) - wrapped
            target = np.array([mean + 0.5 * separation, mean - 0.5 * separation])
            updated |= bool(np.max(np.abs(positions[[front, rear]] - target)) > 1e-7)
            positions[[front, rear]] = target
        return updated

    def _refresh_observations(self):
        env = self.env
        env.base_pos.copy_(env.robot.get_pos())
        env.base_quat.copy_(env.robot.get_quat())
        env.base_euler.copy_(quat_to_xyz(env.base_quat, rpy=True, degrees=True))
        env.terrain_height.copy_(env.terrain.height_at(env.base_pos[:, :2]))
        env.base_height.copy_(env.base_pos[:, 2] - env.terrain_height)
        env.projected_gravity.copy_(transform_by_quat(env.global_gravity_dir, inv_quat(env.base_quat)))
        env.joint_pos.copy_(env.robot.get_dofs_position(env.joints_dof_idx))
        env.leg_length.copy_(compute_leg_length(
            env.joint_pos, env.leg_front_joint_indices, env.leg_rear_joint_indices, self.upper, self.lower,
        ))
        env.leg_angle.copy_(compute_leg_angle(env.joint_pos, env.leg_front_joint_indices, env.leg_rear_joint_indices))
        env.target_joint_pos.copy_(env.joint_pos)
        for name in (
            "base_lin_vel", "base_ang_vel", "joint_vel", "wheel_vel", "target_wheel_vel",
            "actions", "last_actions", "second_last_actions", "action_history_steps",
            "gas_spring_force", "wheel_contact", "wheel_normal_force", "wheel_tangential_force", "base_contact",
        ):
            getattr(env, name).zero_()
        env.base_contact_regions.reset()
        env._update_encoder_measurements()

        # 暂停时无加速，用 IMU 安装 link 的姿态计算静止比力。步进后恢复 Genesis IMU 采样。
        gravity = env.scene.rigid_solver.get_gravity()
        env.true_imu_lin_acc.copy_(transform_by_quat(-gravity, inv_quat(self.imu_link.get_quat(relative=False))))
        env.true_imu_ang_vel.zero_()
        imu = env.sensor_noise.imu_options(env.imu_cfg)
        for key, value, truth in (("acc", env.imu_lin_acc, env.true_imu_lin_acc), ("gyro", env.imu_ang_vel, env.true_imu_ang_vel)):
            value.copy_(truth + value.new_tensor(imu[f"{key}_bias"]))
            std = imu[f"{key}_noise"]
            if np.any(std):
                value.add_(torch.randn_like(value) * value.new_tensor(std))

        if env.tof is not None:
            env.tof_distances.copy_(env.tof.read(after_reset=True, strength=env.sensor_noise.strength))
            env.tof_clock.reset()
            if env.tof_history is not None:
                env.tof_history.reset(env.tof_distances)
                env.true_tof_distances.copy_(env.tof.read_ground_truth(after_reset=True, refresh_context=False))
                env.true_tof_history.reset(env.true_tof_distances)
        env.return_to_drive()
        env_ids = torch.arange(env.num_envs, device=env.device)
        env._reset_motor_control(env_ids)
        env._reset_observation_history(env_ids)
        env._update_observations()
