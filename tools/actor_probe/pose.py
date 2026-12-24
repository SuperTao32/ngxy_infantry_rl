"""放置一台 Genesis 机器人并刷新静止姿态对应的策略观测。"""

from collections.abc import Mapping
import math
from pathlib import Path

import torch
from genesis.utils.geom import inv_quat, quat_to_xyz, transform_by_quat, xyz_to_quat

from src.genesis.sensors.imu_gravity import InfantryMahonyGravity
from src.genesis.sensors.substep_imu import read_static_imu, read_substep_imu
from src.genesis.tasks.recovery.config import get_reset_pos_cfg
from src.genesis.tasks.recovery.reset_sampling import RecoveryResetSampler
from src.genesis.utils.kinematics import compute_leg_angle, compute_leg_length


from .pose_geometry import LEG_FIELDS, POSE_FIELDS, RPY_FIELDS, LegClosure, LegPoseGeometry


class ActorProbePose:
    def __init__(self, env):
        if env.num_envs != 1:
            raise ValueError("ActorProbePose requires one robot")
        self.env = env
        self._checkpoint_gravity = env._imu_gravity
        self._select_gravity_estimator()
        self.upper = env.leg_upper_link_length
        self.lower = env.leg_lower_link_length
        coordinates = {joint.name: joint.qs_idx_local[0] for joint in env.robot.joints if joint.n_qs == 1}
        if env.robot.n_qs != 7 + len(coordinates) or list(env.robot.joints[0].qs_idx_local) != list(range(7)):
            raise ValueError("Pose editing requires a floating base followed by scalar joints.")
        motor_names = env.env_cfg["joint_names"]
        leg_coordinates = [
            (coordinates[motor_names[front]], coordinates[motor_names[rear]])
            for front, rear in zip(env.leg_front_joint_indices, env.leg_rear_joint_indices)
        ]
        self.geometry = LegPoseGeometry(self.upper, self.lower, env.max_leg_length, leg_coordinates)
        self.closure = LegClosure(env.robot.morph.file, coordinates, motor_names, env.env_cfg["wheel_names"])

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
            if self.geometry.edit_legs(positions, edits):
                self.closure.solve(positions)
                qpos[0].copy_(qpos.new_tensor(positions))
        if not torch.isfinite(qpos).all():
            raise ValueError("Pose values exceed the simulator's numeric range.")

        # 约束求解和输入校验通过后才修改仿真。在当前场景时间重新计算 link 和 geom 位姿。
        env.robot.set_qpos(qpos, zero_velocity=True)
        self._refresh_observations()

    def _select_gravity_estimator(self):
        env = self.env
        if not env.sensor_noise.config["enabled"]:
            env._imu_gravity = self._checkpoint_gravity
        elif not isinstance(env._imu_gravity, InfantryMahonyGravity):
            zero_deg = env.obs_cfg.get("imu", {}).get("euler_zero_deg", (0.0, 0.0))
            env._imu_gravity = InfantryMahonyGravity(env.imu_ang_vel, zero_deg)

    def set_sensor_noise(self, enabled, *, stationary):
        """暂停或运行时切换测量误差，立即刷新当前帧和延迟历史。"""
        env = self.env
        env_ids = torch.arange(env.num_envs, device=env.device)
        env.sensor_noise.set_enabled(enabled, env_ids)
        env._update_encoder_measurements()
        previous = env._imu_gravity
        self._select_gravity_estimator()
        self._refresh_imu(env_ids, stationary=stationary, initialize=env._imu_gravity is not previous)
        env._reset_observation_history(env_ids)
        env._update_observations()

    def _refresh_imu(self, env_ids, *, stationary, initialize):
        env = self.env
        if initialize:
            env._reset_imu_gravity(env_ids)
        if stationary:
            if not env.sensor_noise.config["enabled"]:
                env.imu_ang_vel.zero_()
                return
            acceleration, gyro = read_static_imu(env.imu, -env.projected_gravity * env.gravity_magnitude)
        else:
            acceleration, gyro = read_substep_imu(env.imu)
        env.imu_lin_acc.copy_(acceleration)
        env.imu_ang_vel.copy_(env._actor_gyro(gyro))
        if initialize and env._imu_gravity is not None:
            # 切换解算器时用当前样本初始化，预览不推进物理时间。
            env._imu_gravity.update(acceleration, gyro, 0.0)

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

        env.true_imu_ang_vel.zero_()
        env_ids = torch.arange(env.num_envs, device=env.device)
        self._refresh_imu(env_ids, stationary=True, initialize=True)

        if env.tof is not None:
            env.tof_distances.copy_(env.tof.read(after_reset=True, strength=env.sensor_noise.strength))
            env.tof_clock.reset()
            if env.tof_history is not None:
                env.tof_history.reset(env.tof_distances)
                env.true_tof_distances.copy_(env.tof.read_ground_truth(after_reset=True, refresh_context=False))
                env.true_tof_history.reset(env.true_tof_distances)
        env.return_to_drive()
        env._reset_motor_control(env_ids)
        env._reset_observation_history(env_ids)
        env._update_observations()
