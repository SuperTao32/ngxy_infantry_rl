"""Gas spring joint names and nominal force law for the wheel-leg robots."""

GAS_SPRING_JOINT_NAMES = ("left_spring2_joint", "right_spring2_joint")
GAS_SPRING_COMPONENT_JOINT_NAMES = frozenset(
    (*GAS_SPRING_JOINT_NAMES, "left_spring1_joint", "right_spring1_joint")
)

GAS_SPRING_PRELOAD_FORCE = 400.0  # N
GAS_SPRING_STIFFNESS = 2857.14  # N/m
GAS_SPRING_QUADRATIC_STIFFNESS = 0.0  # N/m²
GAS_SPRING_DAMPING = 0.0  # N·s/m
GAS_SPRING_STROKE_AT_ZERO_POSITION = 0.054  # m
GAS_SPRING_MAX_COMPRESSION = 0.0675  # m


def gas_spring_extension_sign(lower, upper):
    """Return the joint sign of the longer stroke from the model's reference position."""
    return -1.0 if -lower > upper else 1.0


def gas_spring_force_at_compression(compression, velocity, *, preload_force, stiffness, quadratic_stiffness, damping):
    return preload_force + stiffness * compression + quadratic_stiffness * compression**2 - damping * velocity
