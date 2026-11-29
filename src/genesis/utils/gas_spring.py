"""训练与悬挂调试共用的气弹簧力曲线。"""

from assets.robot.gas_spring import GAS_SPRING_STROKE_AT_ZERO_POSITION, gas_spring_extension_sign, gas_spring_force_at_compression


def gas_spring_extension_signs(robot, joint_names):
    """用滑动关节从零位到伸长端的较长行程确定伸长方向。"""
    limits = (robot.get_joint(name).dofs_limit[0] for name in joint_names)
    return tuple(gas_spring_extension_sign(lower, upper) for lower, upper in limits)


def gas_spring_force(
    position, velocity, *, preload_force, stiffness, quadratic_stiffness, damping, max_compression,
    stroke_at_zero_position=GAS_SPRING_STROKE_AT_ZERO_POSITION, extension_sign=1.0,
):
    stroke = stroke_at_zero_position - extension_sign * position
    compression = stroke.clamp(0.0, max_compression)
    force = gas_spring_force_at_compression(
        compression, extension_sign * velocity,
        preload_force=preload_force, stiffness=stiffness, quadratic_stiffness=quadratic_stiffness, damping=damping,
    )
    return extension_sign * force.masked_fill(stroke < 0.0, 0.0)
