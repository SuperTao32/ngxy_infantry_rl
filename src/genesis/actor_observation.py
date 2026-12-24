"""Genesis 和 sim2sim 共用的物理量观测顺序。"""


def actor_observation_components(env, commands, jump_phase, *, imu_ang_vel, projected_gravity, tof_distance):
    return {
        "imu_ang_vel": imu_ang_vel,
        "projected_gravity": projected_gravity,
        "joint_pos": env.measured_joint_pos - env.default_joint_pos,
        "joint_vel": env.measured_joint_vel,
        "wheel_vel": env.measured_wheel_vel,
        "leg_length": env.measured_leg_length,
        "actions": env.actions,
        "tof_distance": tof_distance,
        "commands": commands,
        "jump_phase": jump_phase,
    }
