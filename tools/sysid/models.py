"""为悬空回放和辨识加载 MuJoCo 模型并构造闭链初态。"""

from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

from tools.sysid.gas_spring import configure_gas_spring
from tools.sysid.targets import active_joints, drive_actuators


def load_suspended_spec(target: str, model_path: Path, *, kp: float | None = None, kd: float | None = None) -> mujoco.MjSpec:
    """省略 kd 时保留力矩接口，轮速反馈只需 kd，位置反馈同时传入 kp 和 kd。"""
    path = model_path.resolve()
    spec = mujoco.MjSpec.from_file(str(path))
    # 导出的 XML 可在其他目录重新加载网格。
    spec.meshdir = str((path.parent / spec.meshdir).resolve())
    for name in drive_actuators(target).values():
        actuator = spec.actuator(name)
        if actuator is None:
            raise ValueError(f"模型中找不到执行器 {name}，请检查对象和 MJCF 是否匹配")
        if kd is None:
            actuator.set_to_motor()
            continue
        # 目标和反馈在执行器坐标中乘以 gear，执行器力矩转回关节时再乘一次。
        gear_squared = float(actuator.gear[0]) ** 2
        if not gear_squared > 0:
            raise ValueError(f"{name}: 闭环控制需要非零的关节传动比")
        if kp is None:
            actuator.set_to_velocity(kv=kd / gear_squared)
        else:
            actuator.set_to_position(kp=kp / gear_squared, kv=kd / gear_squared)

    if target != "wheels":
        side = target.removesuffix("_leg")
        configure_gas_spring(spec, f"{side}_spring2_joint")
    return spec


def make_leg_initial_state(model: mujoco.MjModel, target: str, measured_angles) -> np.ndarray:
    """固定首帧的实测主动关节角度，在限位内求解从动关节。"""
    if not np.isin(model.jnt_type, (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)).all():
        raise ValueError("求解单腿初态需要固定基座且只包含转动或滑动关节的模型")

    active = [model.joint(name).id for name in active_joints(target).values()]
    angles = np.asarray(measured_angles, dtype=float)
    if angles.shape != (len(active),) or not np.isfinite(angles).all():
        raise ValueError("首帧主动关节角度必须是两个有限值")
    side = target.removesuffix("_leg")
    wheel = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_wheel_joint")
    passive = [joint for joint in range(model.njnt) if joint not in (*active, wheel)]
    passive_qpos = model.jnt_qposadr[passive]
    data = mujoco.MjData(model)
    data.qpos[model.jnt_qposadr[active]] = angles

    def closure(positions):
        data.qpos[passive_qpos] = positions
        mujoco.mj_fwdPosition(model, data)
        return data.efc_pos[data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY]

    # 从 MJCF 的装配姿态出发，轮轴转角沿用模型默认值。
    initial = model.qpos0[passive_qpos]
    residual = closure(initial)
    if passive and np.max(np.abs(residual), initial=0.0) > 1e-8:
        limited = model.jnt_limited[passive]
        lower = np.where(limited, model.jnt_range[passive, 0], -np.inf)
        upper = np.where(limited, model.jnt_range[passive, 1], np.inf)
        # 某些 MJCF 的参考姿态贴着限位，求解器从限位内很小的一步开始。
        solution = least_squares(
            closure,
            np.clip(initial, lower, upper),
            bounds=(lower, upper),
            ftol=1e-12,
            xtol=1e-10,
            gtol=1e-12,
        )
        data.qpos[passive_qpos] = solution.x
        residual = solution.fun

    error = np.max(np.abs(residual), initial=0.0)
    if not np.isfinite(error) or error > 1e-3:
        raise ValueError(f"首帧无法求得闭链初态（最大约束残差 {error:.3g}），请检查模型、关节零位和首帧角度")
    state_kind = mujoco.mjtState.mjSTATE_FULLPHYSICS
    state = np.empty(mujoco.mj_stateSize(model, state_kind))
    mujoco.mj_getState(model, data, state, state_kind)
    return state


def set_joint_scalar(joint, attr: str, value: float) -> None:
    if attr == "damping" and isinstance(joint.damping, np.ndarray):
        # MuJoCo 3.10 的第一个多项式阻尼系数是线性黏性阻尼。
        joint.damping[0] = value
    else:
        setattr(joint, attr, value)


def joint_modifier(joint_name: str, attr: str):
    def modifier(spec, parameter):
        set_joint_scalar(spec.joint(joint_name), attr, float(parameter.value[0]))

    return modifier
