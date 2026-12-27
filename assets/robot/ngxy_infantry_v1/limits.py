"""NGXY infantry v1 新 rear1 限位块对应的控制范围，单位 m、rad。"""

# 关节零位时 base 到轮底约 78.2 mm，复位时留 1.8 mm 间隙。
RESET_HEIGHT_M = 0.08
MIN_BASE_HEIGHT_M = 0.08
STANDING_HEIGHT_M = 0.10
# rear2 = 0.944 时，直立车身、前后电机均角为零的轮底距离约为 0.258 m。
MAX_BASE_HEIGHT_M = 0.25
# 闭链在伸腿限位处的电机角差约 1.2445 rad，控制目标略留余量。
MAX_MOTOR_SEPARATION_RAD = 1.24
