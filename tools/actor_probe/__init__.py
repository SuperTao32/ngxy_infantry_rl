"""在 Genesis 中摆放轮腿机器人，对照部署策略的输入和输出。"""

SIMULATION_SWITCHES = {
    "action_delay": "Action delay",
    "obs_delay": "Observation delay",
    "motor_torque_model": "Motor torque response",
}

IMU_POSITION_FIELDS = ("x_m", "y_m", "z_m")
IMU_ANGLE_FIELDS = ("roll_deg", "pitch_deg", "yaw_deg")
