"""以训练配置在 MuJoCo 中运行单台轮腿底盘。"""

from functools import partial
import math

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from tensordict import TensorDict
import torch

from assets.robot.gas_spring import (
    GAS_SPRING_DAMPING,
    GAS_SPRING_JOINT_NAMES,
    GAS_SPRING_MAX_COMPRESSION,
    GAS_SPRING_PRELOAD_FORCE,
    GAS_SPRING_QUADRATIC_STIFFNESS,
    GAS_SPRING_STIFFNESS,
    gas_spring_extension_sign,
)
from src.genesis.action_delay import PolicyActionQueue, resolve_action_delay_substeps
from src.genesis.actor_observation import actor_observation_components
from src.genesis.motor import FirstOrderDCMotor
from src.genesis.observation_delay import DEFAULT_OBS_DELAY_SUBSTEPS, ObservationDelay
from src.genesis.sensors.tof import ToFHistory, ToFSamplingClock, resolve_tof_cfg, tof_direction
from src.genesis.tasks.jump.config import MODE_NAMES
from src.genesis.terrains.stairs_up import PARAMETERS as STAIRS_UP
from src.genesis.utils.gas_spring import gas_spring_force
from src.genesis.utils.kinematics import compute_leg_length, constrain_leg_targets
from src.genesis.utils.tensor_utils import as_gain_tensor

from .rmuc2027 import B_RED_CLEARANCE, B_RED_SPAWN_XY, COLLISION_GROUP, load_field


PHYSICS_DT = 0.001


def _row(values):
    return torch.tensor(values, dtype=torch.float32).unsqueeze(0)


class MujocoSimulation:
    num_envs = 1

    def __init__(
        self, model_path, env_cfg, obs_cfg, command_cfg, *, tof_observation_enabled=False, scene="flat", tunnel_height=B_RED_CLEARANCE,
        highland_collision="box",
    ):
        self.scene = scene
        self.env_cfg, self.obs_cfg = env_cfg, obs_cfg
        self.dt = float(env_cfg.get("control_dt", 0.01))
        if not math.isfinite(self.dt) or self.dt < PHYSICS_DT:
            raise ValueError("control_dt 必须是 1 ms 的正整数倍")
        self.substeps = round(self.dt / PHYSICS_DT)
        if not math.isclose(self.dt, self.substeps * PHYSICS_DT, abs_tol=1e-12, rel_tol=0.0):
            raise ValueError("control_dt 必须是 1 ms 的正整数倍")

        self.standing_height = float(env_cfg.get("standing_height_m", 0.08))
        self.reset_height = float(env_cfg.get("reset_height_m", self.standing_height))
        self.model = self._load_model(model_path, tunnel_height, highland_collision)
        self.data = mujoco.MjData(self.model)
        self.base = self.model.body(env_cfg.get("base_link_name", "base_link")).id
        base_joint = self.model.body_jntadr[self.base]
        if self.model.body_jntnum[self.base] != 1 or self.model.jnt_type[base_joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("MuJoCo 模型需要一个自由浮动的底盘根关节")
        base_qpos = self.model.jnt_qposadr[base_joint]
        self.base_qpos = slice(base_qpos, base_qpos + 7)

        joint_names, wheel_names = env_cfg["joint_names"], env_cfg["wheel_names"]
        self.num_joints, self.num_wheels = len(joint_names), len(wheel_names)
        self.num_actions = self.num_joints + self.num_wheels
        if (self.num_joints, self.num_wheels, env_cfg["num_actions"]) != (4, 2, 6):
            raise ValueError("需要四个腿关节、两个轮关节及对应的六维策略输出")
        joints = [self.model.joint(name).id for name in (*joint_names, *wheel_names)]
        if not np.all(self.model.jnt_type[joints] == mujoco.mjtJoint.mjJNT_HINGE):
            raise ValueError("腿电机和轮电机必须使用铰链关节")
        self.motor_dofs = self.model.jnt_dofadr[joints]
        self.leg_qpos = self.model.jnt_qposadr[joints[:self.num_joints]]
        self.leg_front_joint_indices = tuple(joint_names.index(name) for name in env_cfg["leg_front_joint_names"])
        self.leg_rear_joint_indices = tuple(joint_names.index(name) for name in env_cfg["leg_rear_joint_names"])
        self.leg_upper_link_length = float(env_cfg.get("leg_upper_link_length", 0.21))
        self.leg_lower_link_length = float(env_cfg.get("leg_lower_link_length", 0.25))
        self.max_motor_separation = math.pi - float(env_cfg.get("upper_links_min_angle", 0.5 * math.pi))

        self.default_joint_pos = _row([env_cfg["default_joint_pos"][name] for name in joint_names])
        self._motor_offsets = torch.zeros_like(self.default_joint_pos)
        self.actions = torch.zeros((1, self.num_actions))
        self.target_joint_pos = self.default_joint_pos.clone()
        self.target_wheel_vel = torch.zeros((1, self.num_wheels))
        self.joint_motor_torque = torch.zeros_like(self.target_joint_pos)
        self.wheel_motor_torque = torch.zeros_like(self.target_wheel_vel)
        self.joint_kp = as_gain_tensor(env_cfg["joint_kp"], self.num_joints, device="cpu")
        self.joint_kd = as_gain_tensor(env_cfg["joint_kd"], self.num_joints, device="cpu")
        self.wheel_kd = as_gain_tensor(env_cfg["wheel_kd"], self.num_wheels, device="cpu")
        self.joint_force_limit = as_gain_tensor(env_cfg.get("joint_force_limit", 54.0), self.num_joints, device="cpu")
        self.wheel_force_limit = as_gain_tensor(env_cfg.get("wheel_force_limit", 5.0), self.num_wheels, device="cpu")
        self._configure_springs()

        low, high = command_cfg["base_height_range"]
        self.default_command_height = min(max(self.standing_height, low), high)
        self.commands = _row([0.0, 0.0, self.default_command_height])
        self._jump_mode = torch.zeros((1, len(MODE_NAMES)))
        self._jump_phase = torch.zeros((1, 4))

        self._imu_site = self.model.site("sim2sim_imu").id
        self._imu_position = self.model.site_pos[self._imu_site].copy()
        self._imu_mount_rotation = torch.eye(3)
        self._gyro = self.data.sensor("sim2sim_gyro")
        self._acceleration = self.data.sensor("sim2sim_acceleration")

        self.tof_cfg = resolve_tof_cfg(obs_cfg.get("tof"))
        sensors = self.tof_cfg.get("sensors", ()) if self.tof_cfg["enabled"] else ()
        self.tof_distances = torch.zeros((1, len(sensors)))
        self._tof_clock = ToFSamplingClock(self.tof_cfg, self.dt) if self.tof_cfg["enabled"] else None
        self._tof_history = ToFHistory(self.tof_distances, self.tof_cfg) if self.tof_cfg["include_in_observation"] else None
        self._tof_enabled = tof_observation_enabled
        if self._tof_clock is not None:
            self._tof_body = self.model.body(self.tof_cfg.get("link_name", "base_link")).id
            self._tof_rays = [(np.asarray(sensor["pos_offset"]), np.asarray(tof_direction(sensor))) for sensor in sensors]
            self._field_groups = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
            if self.scene == "rmuc2027":
                self._field_groups[COLLISION_GROUP] = 1

        self._obs_delay = None
        self._configure_action_delay(env_cfg)
        self._configure_torque_response(env_cfg)
        self.place(self.model.qpos0)
        self.set_observation_delay_enabled(obs_cfg.get("random_delay", False))

    def _load_model(self, model_path, tunnel_height, highland_collision):
        spec = mujoco.MjSpec.from_file(str(model_path))
        spec.option.timestep = PHYSICS_DT
        spec.option.gravity[:] = (0.0, 0.0, -float(self.env_cfg.get("gravity_magnitude", 9.81)))
        # 为 ToF 射线预留场地碰撞组，跳过机器人和外观网格。
        for geom in spec.geoms:
            if geom.group == 0 or (self.scene == "rmuc2027" and geom.group == COLLISION_GROUP):
                geom.group = 1
        if self.scene in ("flat", "stairs_up"):
            base = spec.body(self.env_cfg.get("base_link_name", "base_link"))
            base.pos[2] = self.reset_height
            if self.scene == "stairs_up":
                # 前沿固定在世界 x=0，改变出生距离时无需重新编译场景。
                base.pos[0] = -1.0
                half_height = STAIRS_UP["step_height"] / 2
                spec.worldbody.add_geom(
                    name="sim2sim_step", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=(5., 0., half_height), size=(5., 4., half_height),
                    rgba=(0.52, 0.54, 0.56, 1.0), friction=(1.0, 0.01, 0.01),
                )
                spec.stat.extent = 1.3
                spec.stat.meansize = 0.05
            spec.worldbody.add_geom(
                name="sim2sim_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0.0, 0.0, 0.05),
                rgba=(0.32, 0.34, 0.36, 1.0), friction=(1.0, 0.01, 0.01),
            )
        elif self.scene == "rmuc2027":
            field = load_field(tunnel_height, highland_collision=highland_collision)
            spec.attach(field, frame=spec.worldbody.add_frame(), prefix="")
            base = spec.body(self.env_cfg.get("base_link_name", "base_link"))
            base.pos[:] = (*B_RED_SPAWN_XY, self.reset_height)
            # 保持近距离跟车视角的裁剪范围和接触标记尺寸。
            spec.stat.extent = 1.3
            spec.stat.meansize = 0.05
        else:
            raise ValueError(f"未知场景 {self.scene}")
        spec.worldbody.add_light(pos=(1.0, -1.0, 4.0), dir=(0.0, 0.0, -1.0))
        imu_cfg = self.obs_cfg.get("imu", {})
        imu_body = spec.body(imu_cfg.get("link_name", self.env_cfg.get("base_link_name", "base_link")))
        if imu_body is None:
            raise ValueError("MuJoCo 模型缺少 checkpoint 配置的 IMU 安装连杆")
        imu_body.add_site(name="sim2sim_imu", pos=imu_cfg.get("pos_offset", (0.0, 0.0, 0.0)), size=(0.002,) * 3)
        for name, sensor_type in (("gyro", mujoco.mjtSensor.mjSENS_GYRO), ("acceleration", mujoco.mjtSensor.mjSENS_ACCELEROMETER)):
            spec.add_sensor(name=f"sim2sim_{name}", type=sensor_type, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="sim2sim_imu")
        return spec.compile()

    def _configure_springs(self):
        self.spring_signs = {}
        spring_joints = []
        for name in self.env_cfg.get("spring_names", GAS_SPRING_JOINT_NAMES):
            joint = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint == -1:
                continue
            if self.model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_SLIDE:
                raise ValueError(f"气弹簧关节 {name} 必须为滑动关节")
            spring_joints.append(joint)
            self.spring_signs[name] = gas_spring_extension_sign(*self.model.jnt_range[joint])
        self._spring_qpos = self.model.jnt_qposadr[spring_joints]
        self._spring_dofs = self.model.jnt_dofadr[spring_joints]
        self._spring_force = partial(
            gas_spring_force,
            extension_sign=_row(list(self.spring_signs.values())),
            preload_force=self.env_cfg.get("gas_spring_preload_force", GAS_SPRING_PRELOAD_FORCE),
            stiffness=self.env_cfg.get("gas_spring_stiffness", GAS_SPRING_STIFFNESS),
            quadratic_stiffness=self.env_cfg.get("gas_spring_quadratic_stiffness", GAS_SPRING_QUADRATIC_STIFFNESS),
            damping=self.env_cfg.get("gas_spring_damping", GAS_SPRING_DAMPING),
            max_compression=self.env_cfg.get("gas_spring_max_compression", GAS_SPRING_MAX_COMPRESSION),
        )

    def leg_lengths(self, positions):
        return compute_leg_length(
            positions, self.leg_front_joint_indices, self.leg_rear_joint_indices,
            self.leg_upper_link_length, self.leg_lower_link_length,
        )

    def _observe_physics(self):
        self.joint_pos = _row(self.data.qpos[self.leg_qpos])
        self.measured_joint_pos = self.joint_pos - self._motor_offsets
        joint_dofs, wheel_dofs = np.split(self.motor_dofs, [self.num_joints])
        self.measured_joint_vel = _row(self.data.qvel[joint_dofs])
        self.measured_wheel_vel = _row(self.data.qvel[wheel_dofs])
        self.measured_leg_length = self.leg_lengths(self.measured_joint_pos)
        self.imu_ang_vel = _row(self._gyro.data)
        self.projected_gravity = _row(-self.data.xmat[self.base].reshape(3, 3)[2])

    def _read_tof(self):
        rotation = self.data.xmat[self._tof_body].reshape(3, 3)
        origin = self.data.xpos[self._tof_body]
        low, high = self.tof_cfg["min_range_m"], self.tof_cfg["max_range_m"]
        for i, (position, direction) in enumerate(self._tof_rays):
            distance = mujoco.mj_ray(
                self.model, self.data, origin + rotation @ position, rotation @ direction, self._field_groups, True, -1, None,
            )
            self.tof_distances[0, i] = min(max(distance, low), high) if distance >= 0.0 else high

    def _observation_components(self):
        tof = self._tof_history.observation() if self._tof_history is not None else self.actions[:, :0]
        return actor_observation_components(
            self, torch.cat((self.commands, self._jump_mode), dim=-1), self._jump_phase,
            imu_ang_vel=self.imu_ang_vel, projected_gravity=self.projected_gravity,
            tof_distance=tof if self._tof_enabled else torch.zeros_like(tof),
        )

    def _update_observations(self, *, advance_delay=False):
        components = self._observation_components()
        if self._obs_delay is not None:
            obs = self._obs_delay.update(torch.cat(tuple(components.values()), dim=-1), advance=advance_delay)
            widths = [part.shape[-1] for part in components.values()]
            components = dict(zip(components, obs.split(widths, dim=-1), strict=True))
        for name in ("imu_ang_vel", "projected_gravity"):
            components[name] = self.imu_vector_in_mount(components[name])
        self._components = components
        self._obs = TensorDict({"policy": torch.cat(tuple(components.values()), dim=-1)}, batch_size=[1])

    def get_observations(self):
        return self._obs

    def get_observation_components(self):
        return {name: values[0] for name, values in self._components.items()}

    def set_observation_delay_enabled(self, enabled):
        if bool(enabled) != (self._obs_delay is not None):
            bounds = self.obs_cfg.get("obs_delay_substeps", DEFAULT_OBS_DELAY_SUBSTEPS)
            self._obs_delay = ObservationDelay(bounds, 1, "cpu", self.substeps) if enabled else None
        self._update_observations()

    def set_fixed_motor_offsets(self, offsets):
        values = _row(offsets)
        if values.shape != self._motor_offsets.shape or not values.isfinite().all():
            raise ValueError("需要四个有限的腿关节零点偏差")
        self._motor_offsets = values
        self._observe_physics()
        if self._obs_delay is not None:
            self._obs_delay.reset(slice(None))
        self._update_observations()

    def set_imu_mount_offsets(self, position_m, rpy_deg):
        position = self._imu_position + np.asarray(position_m)
        angles = np.asarray(rpy_deg)
        if position.shape != (3,) or angles.shape != (3,) or not (np.isfinite(position).all() and np.isfinite(angles).all()):
            raise ValueError("IMU 安装偏差需要三维有限的位置和角度")
        self._imu_mount_rotation = torch.tensor(Rotation.from_euler("xyz", angles % 360.0, degrees=True).as_matrix(), dtype=torch.float32)
        self.model.site_pos[self._imu_site] = position
        mujoco.mj_forward(self.model, self.data)
        self._update_observations()

    def imu_vector_in_mount(self, vector):
        return vector @ self._imu_mount_rotation

    def get_imu_acceleration(self):
        return self.imu_vector_in_mount(_row(self._acceleration.data))

    def _configure_action_delay(self, cfg):
        bounds = cfg.get("action_delay_substeps")
        bounds = (self.substeps,) * 2 if bounds is None else resolve_action_delay_substeps(bounds)
        self._action_delay = PolicyActionQueue(bounds, self.actions) if cfg["simulate_action_latency"] and bounds[1] else None

    def _configure_torque_response(self, cfg):
        self._motors = []
        for group, torque in (("joint", self.joint_motor_torque), ("wheel", self.wheel_motor_torque)):
            motor_cfg = cfg.get(f"{group}_dc_motor")
            time_constant = float(cfg.get(f"{group}_torque_time_constant_s", 0.0))
            delay = float(cfg.get(f"{group}_actuator_delay_s", 0.0))
            model = FirstOrderDCMotor(
                torque, dt=PHYSICS_DT, time_constant_s=time_constant, delay_s=delay, dc_motor=motor_cfg,
            ) if motor_cfg is not None or time_constant or delay else None
            self._motors.append(model)

    def motor_targets(self, actions, *, jump_active=False):
        leg, wheel = actions.split((self.num_joints, self.num_wheels), dim=-1)
        joint_targets = self.default_joint_pos + leg * self.env_cfg["joint_pos_scale"] + self._motor_offsets
        # 跳跃回放使用完整的活动状态，one-hot 在落地前已清零。
        if not jump_active:
            joint_targets = constrain_leg_targets(
                joint_targets, self.leg_front_joint_indices, self.leg_rear_joint_indices, self.max_motor_separation,
            )
        return joint_targets, wheel * self.env_cfg["wheel_vel_scale"]

    def sample_motor_torques(self, enabled):
        if not enabled:
            self.joint_motor_torque.zero_()
            self.wheel_motor_torque.zero_()
            self.data.qfrc_applied[self.motor_dofs] = 0.0
        return _row(self.data.qfrc_applied[self.motor_dofs])

    def _apply_control(self, actions, *, jump_active):
        self.target_joint_pos, self.target_wheel_vel = self.motor_targets(actions, jump_active=jump_active)
        joint_pos = _row(self.data.qpos[self.leg_qpos])
        joint_vel, wheel_vel = _row(self.data.qvel[self.motor_dofs]).split((self.num_joints, self.num_wheels), dim=-1)
        joint_ref = self.joint_kp * (self.target_joint_pos - joint_pos) - self.joint_kd * joint_vel
        wheel_ref = self.wheel_kd * (self.target_wheel_vel - wheel_vel)
        for reference, velocity, limit, motor, out in zip(
            (joint_ref, wheel_ref), (joint_vel, wheel_vel), (self.joint_force_limit, self.wheel_force_limit),
            self._motors, (self.joint_motor_torque, self.wheel_motor_torque), strict=True,
        ):
            if motor is None:
                out.copy_(reference.clamp(-limit, limit))
            else:
                motor.compute(reference, velocity, limit)
        self.data.qfrc_applied[self.motor_dofs] = torch.cat((self.joint_motor_torque, self.wheel_motor_torque), dim=-1)[0].numpy()
        if self.spring_signs:
            self.data.qfrc_applied[self._spring_dofs] = self._spring_force(
                _row(self.data.qpos[self._spring_qpos]), _row(self.data.qvel[self._spring_dofs]),
            )[0].numpy()

    def place(self, qpos, *, reset_command=False):
        # 清理接触求解器的 warm start 和上一次运行留下的力。
        time = self.data.time
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = qpos
        self.data.time = time
        if reset_command:
            self.commands[0] = torch.tensor((0.0, 0.0, self.default_command_height))
        self.actions.zero_()
        if self._action_delay is not None:
            self._action_delay.reset(slice(None))
        for motor in self._motors:
            if motor is not None:
                motor.reset(slice(None))
        self.joint_motor_torque.zero_()
        self.wheel_motor_torque.zero_()
        mujoco.mj_forward(self.model, self.data)
        if self._tof_clock is not None:
            self._read_tof()
            self._tof_clock.reset()
            if self._tof_history is not None:
                self._tof_history.reset(self.tof_distances)
        if self._obs_delay is not None:
            self._obs_delay.reset(slice(None))
        self._observe_physics()
        self._update_observations()

    @torch.inference_mode()
    def step(self, actions, *, after_motor_control=None, jump_active=False):
        if not actions.isfinite().all():
            raise ValueError("Actor 输出包含非有限值")
        self.actions.copy_(actions)
        queue, delay = self._action_delay, self._obs_delay
        if queue is not None:
            queue.enqueue(self.actions)
        for substep in range(1, self.substeps + 1):
            self._apply_control(self.actions if queue is None else queue.advance(), jump_active=jump_active)
            if after_motor_control is not None:
                after_motor_control()
            previous_time = self.data.time
            mujoco.mj_step(self.model, self.data)
            if not math.isclose(self.data.time, previous_time + PHYSICS_DT, abs_tol=1e-10, rel_tol=0.0):
                raise RuntimeError("MuJoCo 动力学求解失败，物理时钟被重置")
            if delay is not None and substep in delay.capture_substeps:
                mujoco.mj_forward(self.model, self.data)
                self._observe_physics()
                delay.record_substep(substep, torch.cat(tuple(self._observation_components().values()), dim=-1))

        mujoco.mj_forward(self.model, self.data)
        self._observe_physics()
        if self._tof_clock is not None and self._tof_clock.advance().item():
            self._read_tof()
            if self._tof_history is not None:
                self._tof_history.append(self.tof_distances)
        self._update_observations(advance_delay=True)
        return self._obs, None, torch.zeros(1, dtype=torch.bool), {}
