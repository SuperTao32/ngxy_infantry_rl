"""摆放 MuJoCo 底盘，保持训练定义的虚拟腿几何。"""

import math
import warnings

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from assets.robot.gas_spring import GAS_SPRING_COMPONENT_JOINT_NAMES
from src.genesis.tasks.recovery.reset_pose import BASE_NAMES, read_reset_pose
from src.genesis.utils.kinematics import compute_leg_angle
from tools.actor_probe.pose_geometry import LEG_FIELDS, POSE_FIELDS, RPY_FIELDS, LegClosure, LegPoseGeometry


class MujocoProbePose:
    def __init__(self, env, model_path):
        self.env = env
        model = env.model
        self.coordinates = {
            model.joint(joint).name: model.jnt_qposadr[joint] for joint in range(model.njnt)
            if model.jnt_type[joint] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
        }
        legs = [
            (env.leg_qpos[front], env.leg_qpos[rear])
            for front, rear in zip(env.leg_front_joint_indices, env.leg_rear_joint_indices, strict=True)
        ]
        upper, lower = env.leg_upper_link_length, env.leg_lower_link_length
        half = 0.5 * env.max_motor_separation
        max_length = upper * math.sin(half) + math.sqrt(max(lower**2 - (upper * math.cos(half))**2, 0.0))
        self.geometry = LegPoseGeometry(upper, lower, max_length, legs)
        self.closure = LegClosure(model_path, self.coordinates, env.env_cfg["joint_names"], env.env_cfg["wheel_names"])
        self._clearance_data = mujoco.MjData(model)
        self._floor = self.env.model.geom("sim2sim_floor").id
        self._collision_geoms = np.flatnonzero((model.geom_bodyid != 0) & ((model.geom_contype != 0) | (model.geom_conaffinity != 0)))

    def reset(self, template=None):
        env = self.env
        qpos = env.model.qpos0.copy()
        if template is None:
            qpos[env.base_qpos.start + 2] = env.standing_height
            for name, position in {**env.env_cfg["default_joint_pos"], **env.env_cfg.get("reset_joint_pos", {})}.items():
                if name not in self.coordinates and name in GAS_SPRING_COMPONENT_JOINT_NAMES:
                    continue
                qpos[self.coordinates[name]] = position
        else:
            pose = read_reset_pose(template)
            qpos[env.base_qpos] = [pose[name] for name in BASE_NAMES]
            for name, coord in self.coordinates.items():
                qpos[coord] = pose[name] * env.spring_signs.get(name, 1.0)
        self.closure.solve(qpos)
        if template is not None:
            self._clearance_data.qpos[:] = qpos
            mujoco.mj_fwdPosition(env.model, self._clearance_data)
            distances = (
                mujoco.mj_geomDistance(env.model, self._clearance_data, self._floor, geom, 0.01, None)
                for geom in self._collision_geoms
            )
            qpos[env.base_qpos.start + 2] += max(0.0, 0.0001 - min(distances, default=0.01))
        env.place(qpos, reset_command=True)

    def read(self):
        env = self.env
        base = env.data.qpos[env.base_qpos]
        with warnings.catch_warnings():
            # 俯仰 ±90° 时仍可显示等价的 RPY，面板继续沿用用户正在编辑的角度。
            warnings.filterwarnings("ignore", message="Gimbal lock detected")
            rpy = Rotation.from_quat(base[3:], scalar_first=True).as_euler("xyz", degrees=True)
        values = dict(zip(RPY_FIELDS, rpy.tolist(), strict=True))
        values["height_m"] = float(base[2])
        lengths = env.leg_lengths(env.joint_pos)[0].tolist()
        angles = compute_leg_angle(env.joint_pos, env.leg_front_joint_indices, env.leg_rear_joint_indices)[0].tolist()
        for (length_key, angle_key), length, angle in zip(LEG_FIELDS, lengths, angles, strict=True):
            values[length_key] = length
            values[angle_key] = math.degrees(angle)
        return values

    def apply(self, values):
        edits = {key: float(value) for key, value in values.items()}
        if edits.keys() - set(POSE_FIELDS) or not all(map(math.isfinite, edits.values())):
            raise ValueError("姿态字段无效或包含非有限值")
        env = self.env
        qpos = env.data.qpos.copy()
        base = qpos[env.base_qpos]
        if edits.keys() & set(RPY_FIELDS):
            current = self.read()
            rpy = [math.remainder(edits.get(key, current[key]), 360.0) for key in RPY_FIELDS]
            base[3:] = Rotation.from_euler("xyz", rpy, degrees=True).as_quat(scalar_first=True)
        if "height_m" in edits:
            base[2] = edits["height_m"]
        if self.geometry.edit_legs(qpos, edits):
            self.closure.solve(qpos)
        env.place(qpos)
