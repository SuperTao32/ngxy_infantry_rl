"""两个物理后端共用的轮腿姿态编辑与闭链求解。"""

import math

import mujoco
import numpy as np
from scipy.optimize import least_squares


RPY_FIELDS = ("roll_deg", "pitch_deg", "yaw_deg")
LEG_FIELDS = (
    ("left_leg_length_m", "left_leg_angle_deg"),
    ("right_leg_length_m", "right_leg_angle_deg"),
)
POSE_FIELDS = (*RPY_FIELDS, "height_m", *(field for leg in LEG_FIELDS for field in leg))


class LegClosure:
    """用同一 MJCF 的等式约束求解从动关节，保留给定电机角和轮轴角。"""

    def __init__(self, filename, coordinates, motor_names, wheel_names):
        self.model = mujoco.MjModel.from_xml_path(str(filename))
        self.model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        self.data = mujoco.MjData(self.model)
        model_joints = [self.model.joint(name).id for name in coordinates]
        self.source_qpos = list(coordinates.values())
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
        self.data.qpos[self.model_qpos] = positions[self.source_qpos]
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
        positions[self.source_qpos] = self.data.qpos[self.model_qpos]


class LegPoseGeometry:
    def __init__(self, upper, lower, max_length, leg_coordinates):
        self.upper = upper
        self.lower = lower
        self.min_leg_length = math.sqrt(max(0.0, lower**2 - upper**2))
        self.max_leg_length = max_length
        self.leg_coordinates = leg_coordinates

    def edit_legs(self, positions, edits):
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
