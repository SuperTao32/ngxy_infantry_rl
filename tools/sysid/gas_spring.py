"""Install and fit the gas spring force law in a MuJoCo model."""

import mujoco

from assets.robot.gas_spring import (
    GAS_SPRING_DAMPING,
    GAS_SPRING_MAX_COMPRESSION,
    GAS_SPRING_PRELOAD_FORCE,
    GAS_SPRING_QUADRATIC_STIFFNESS,
    GAS_SPRING_STIFFNESS,
    GAS_SPRING_STROKE_AT_ZERO_POSITION,
    gas_spring_extension_sign,
    gas_spring_force_at_compression,
)

_SPRING_ACTUATOR_GROUP = 30
_SPRING_ACTUATOR_MASK = 1 << _SPRING_ACTUATOR_GROUP
# Order of the coefficients stored in the actuator's biasprm array.
_SPRING_BIAS_NOMINALS = {
    "stroke_at_zero_position": GAS_SPRING_STROKE_AT_ZERO_POSITION,
    "max_compression": GAS_SPRING_MAX_COMPRESSION,
    "preload_force": GAS_SPRING_PRELOAD_FORCE,
    "stiffness": GAS_SPRING_STIFFNESS,
    "quadratic_stiffness": GAS_SPRING_QUADRATIC_STIFFNESS,
    "damping": GAS_SPRING_DAMPING,
}
GAS_SPRING_FIT_NOMINALS = {
    name: _SPRING_BIAS_NOMINALS[name]
    for name in ("preload_force", "stiffness", "quadratic_stiffness", "damping", "stroke_at_zero_position")
}


def configure_gas_spring(spec: mujoco.MjSpec, joint_name: str) -> bool:
    """Configure an installed spring for later activation."""
    joint = spec.joint(joint_name)
    if joint is None:
        return False
    actuator = spec.actuator(f"{joint_name}_ctrl")
    if actuator is None:
        raise ValueError(f"Gas spring joint {joint_name} requires actuator {joint_name}_ctrl")
    if joint.type != mujoco.mjtJoint.mjJNT_SLIDE:
        raise ValueError(f"Gas spring joint {joint_name} must be a slide joint")
    # An exported SysID model already contains its calibrated coefficients.
    if actuator.group != _SPRING_ACTUATOR_GROUP or actuator.biastype != mujoco.mjtBias.mjBIAS_USER:
        actuator.gear[0] = gas_spring_extension_sign(*joint.range)
        actuator.gainprm[0] = 0.0
        actuator.biastype = mujoco.mjtBias.mjBIAS_USER
        actuator.biasprm[:len(_SPRING_BIAS_NOMINALS)] = tuple(_SPRING_BIAS_NOMINALS.values())
        actuator.group = _SPRING_ACTUATOR_GROUP
    # MuJoCo calls actuator biases during compilation before Python model/data exist.
    spec.option.disableactuator |= _SPRING_ACTUATOR_MASK
    return True


def gas_spring_modifier(joint_name: str, parameter: str):
    actuator_name = f"{joint_name}_ctrl"
    bias_index = tuple(_SPRING_BIAS_NOMINALS).index(parameter)

    def modifier(spec, p):
        actuator = spec.actuator(actuator_name)
        if actuator is None or actuator.group != _SPRING_ACTUATOR_GROUP or actuator.biastype != mujoco.mjtBias.mjBIAS_USER:
            raise ValueError(f"请用 --model 指定含气弹簧关节 {joint_name} 和执行器 {actuator_name} 的单腿 MJCF")
        actuator.biasprm[bias_index] = float(p.value[0])

    return modifier


def _gas_spring_bias(model, data, actuator_id):
    if model.actuator_group[actuator_id] != _SPRING_ACTUATOR_GROUP:
        return 0.0

    offset, cap, preload, stiffness, quadratic, damping = model.actuator_biasprm[actuator_id, :len(_SPRING_BIAS_NOMINALS)]
    # The signed unit gear maps actuator travel, speed and force to extension-positive coordinates.
    stroke = offset - data.actuator_length[actuator_id]
    if stroke < 0.0:
        return 0.0
    return gas_spring_force_at_compression(
        min(stroke, cap), data.actuator_velocity[actuator_id],
        preload_force=preload, stiffness=stiffness, quadratic_stiffness=quadratic, damping=damping,
    )


def enable_gas_springs(model: mujoco.MjModel) -> mujoco.MjModel:
    """Enable the configured gas springs on a compiled model."""
    if not (model.actuator_group == _SPRING_ACTUATOR_GROUP).any():
        return model
    if mujoco.get_mjcb_act_bias() is not _gas_spring_bias:
        mujoco.set_mjcb_act_bias(_gas_spring_bias)
    model.opt.disableactuator &= ~_SPRING_ACTUATOR_MASK
    return model


def build_model_with_gas_springs(params, spec: mujoco.MjSpec) -> mujoco.MjModel:
    from mujoco import sysid

    return enable_gas_springs(sysid.apply_param_modifiers(params, spec))
