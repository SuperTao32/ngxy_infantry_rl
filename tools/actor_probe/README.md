# Actor 仿真实车对照

在 MuJoCo 中回放同一 checkpoint 时，可使用相同的探针界面和 CSV 格式。 [MuJoCo Sim2Sim](../../src/mujoco/README.md)

在项目根目录运行，选用实车部署策略对应的 checkpoint，训练配置须使用当前 `ngxy_infantry_v1` 框架的物理量观测。工具从同目录的 `cfgs.pkl` 读取车型和策略配置，对照场景使用平地，默认关闭域随机化、传感器噪声和随机打滑。

```bash
.venv/bin/python -m tools.actor_probe \
  --checkpoint-path logs/your_experiment/version_0000/model_1000.pt \
  --output /tmp/actor_probe.csv
```

也可以用 `-e 实验名 --version 版本号 --checkpoint 轮次` 选择 checkpoint，使用 `--cpu` 可在 CPU 上运行。

- 窗口启动时暂停。可在 `Input` 或 `Output` 页拖动 `Pose` 中的数值，或按 `Ctrl` 点击后输入精确值。车身角度为世界系 RPY，`Base Z` 是机身原点到平地的高度。左右腿各用训练中的虚拟腿长和摆角定位。摆放后速度、动作历史和 GRU/LSTM 记忆归零，立即显示该姿态下的推理结果。
- 新车型可在 `Pose` 中选 `Default pose` 或 [复位目录](../../src/genesis/tasks/recovery/reset_pos/ngxy_infantry_v1) 里的 `pose_leg_*` 模板，再点 `Reset pose`。模板按完整关节姿态复位，并使用训练中的离地校正。复位后暂停并清空策略记忆。
- `Commands` 可输入当前前进速度、偏航角速度和目标高度。`Step` 执行一个控制周期，`Run` 连续执行。每帧记录推理开始时的姿态和实际送入策略的观测。
- `Simulation` 中可独立切换 `Action delay`、`Observation delay` 和 `Motor torque response`。启动时沿用 checkpoint 的开关状态，运行中切换无需复位姿态。
  - Genesis 的 `Sensor noise` 默认关闭，可在面板中切换，或用 `--sensor-noise` 启动。切换时立即刷新观测和延迟历史，CSV 的 `sensor_noise` 记录每帧状态。噪声幅度使用 checkpoint 的 `env_cfg.randomization.sensors`，开启时按配置的 `strength` 采样。
  - IMU 对三轴加速度和三轴角速度施加噪声、偏置和随机游走。关节位置、关节速度和轮速使用各自的编码器噪声和偏置，腿长由测量角度计算。安装偏差和延迟由各自的设置控制，ToF 使用标称测距。
  - 开启 `Sensor noise` 时，所有 checkpoint 都使用 1 kHz Mahony 解算重力投影，并按底盘固件转换角速度。关闭时恢复 checkpoint 的解算方式。旧配置缺少 `imu_projected_gravity` 时，关闭噪声后使用机身姿态计算重力投影。
  - `Action delay` 使用 checkpoint 的策略应用延迟范围，单位为 1 ms 底层控制拍。每次 Actor 发布时为整条动作采样一次。旧配置缺少范围时延迟一个策略周期。关闭后，动作在第一底层拍生效。
  - `Observation delay` 开启时，每个控制周期按 checkpoint 的 `obs_cfg.obs_delay_substeps` 随机回看，默认物理步长为 1 ms。`Input` 显示实际送入策略的那一帧，`Physical` 显示当前测量值。启用和复位时以当前观测填充历史。
  - `Motor torque response` 按 checkpoint 中腿和轮各自的执行器纯延迟和时间常数计算力矩。开启时，未配置电机模型的 checkpoint 使用当前训练配置的电机参数。关闭后使用 Genesis 内置位置和速度控制。
  - 可用 `--action-delay`、`--obs-delay`、`--motor-torque-model` 和对应的 `--no-` 参数覆盖启动状态。`--action-delay-substeps MIN MAX` 和 `--obs-delay-substeps MIN MAX` 可设置范围并开启相应延迟。`--joint-actuator-delay-s` 和 `--wheel-actuator-delay-s` 可分别覆盖两组电机的纯延迟。CSV 同时记录三个开关。
  - 展开 `Leg motor bias (rad)` 可单独调整四个腿电机的关节零点，默认均为 0。正值在动作延迟之后、几何限位之前加到目标角，并从编码器反馈角中扣除。Actor 使用扣除后的关节角计算左右腿长。修改时立即刷新输入、目标和观测延迟历史，复位姿态后保留设置。CSV 中的 `leg_motor_bias_*_rad` 记录每帧的设置值。
  - 展开 `IMU mount offsets` 可调安装偏差。位置 `X / Y / Z` 以米为单位，相对 checkpoint 的标称位置，轴向为 X 前、Y 左、Z 上。角度 `Roll / Pitch / Yaw` 以度为单位，按右手系旋转 IMU 局部轴。角度偏差会立即反映到策略的角速度和重力投影中。位置偏差通过向心和切向加速度影响加速度计。新配置使用与 `infantry-2027` 一致的 1 kHz Mahony 姿态解算，摆放姿态后从新的传感器样本开始估计。交互面板的两组偏差默认均为 0，复位姿态后保留设置。无界面运行可用 `--imu-pos-offset X Y Z` 和 `--imu-rpy-offset ROLL PITCH YAW`，CSV 中以 `imu_mount_` 为前缀记录设置值。
  - 复现某台真机时，可在 `obs_cfg.imu.euler_zero_deg` 中填写该车的 `GENESIS_IMU_EULER_DEG_OFFSET`。两项依固件顺序对应底盘 pitch、roll 的原始 IMU 欧拉角，单位为度。仿真默认使用 `[0, 0]`，该配置与面板临时添加的偏差可分别设置。
- `Motor torque output` 默认开启。取消勾选后，从下一控制步起，四个腿电机和两个轮电机同时切到零力矩控制，actor 继续推理。开关在姿态复位后保留，也可用 `--no-torque-output` 从关闭状态启动。
- `Input` 按从 0 开始的部署输入索引显示。IMU、关节速度、轮速、腿长及指令采用原单位，归一化由策略网络内部执行。关节位置的 `Physical` 是绝对关节角，`Input` 是相对默认关节角的偏差，单位均为 rad。启用 ToF 时，`Input` 沿用各传感器的参考距离处理。
- `Output` 里的 `Raw` 是 actor 原始动作，`Target` 是该动作经缩放和约束换算后的电机目标。`Applied` 是控制周期内最后一次实际下发的位置或速度目标，受当前动作延迟开关影响。暂停预览或关闭力矩输出时，`Applied` 留空。
- `Plots` 实时显示最近 5 秒的仿真数据。可分别勾选左腿、右腿、左轮和右轮，也可点击各图的图例来隐藏 `Target` 或 `Feedback`。目标与 `Output` 的 `Target` 一致，反馈来自同一推理帧的测量值。每条腿显示前后两个电机的绝对关节角（rad），左右轮分别显示角速度（rad/s）。暂停时历史停止滚动，单步仍会更新曲线。重置或手动摆放姿态会清空曲线并显示新的预览点。
- `Plots` 的 `Signal` 下拉框可切换到 `Velocity` 或 `Motor torque`。`Velocity` 显示腿关节和轮子的测量角速度（rad/s）。`Motor torque` 显示第一个物理子步开始前的电机控制力矩（N·m）。力矩需要实际步进才能采集，关闭 `Motor torque output` 后继续步进会记录零力矩。
- 在 `Plots → Signal → IMU` 可查看 IMU 局部轴上的 `imu_ang_vel`（rad/s）、`projected_gravity`（无量纲）和 `imu_lin_acc`（m/s²）。角速度和重力投影对应同一推理帧的 `Input` 页 `Physical` 读数。开启传感器噪声后，静态预览也会显示加速度计测量，并写入 CSV 的 `imu_lin_acc_*_m_s2`。关闭噪声时从物理步进后开始记录。可点击 `x`、`y`、`z` 图例隐藏单个轴。
- `Copy frame CSV` 复制当前显示的一帧，`--output` 持续记录预览帧和物理步。用 `obs_*_input` 和 `action_*_raw` 与实车部署日志按索引对照，`torque_output_enabled` 记录该帧的开关状态。

无图形窗口时，可以固定姿态并导出相同格式的 CSV。可用 `--reset-pose pose_leg_bf` 从指定模板启动，再用姿态参数微调。`--steps` 指定继续执行的物理步数，省略时只做一次静态推理。

```bash
.venv/bin/python -m tools.actor_probe \
  --checkpoint-path logs/your_experiment/version_0000/model_1000.pt \
  --cpu --no-vis --rpy 0 -8 0 --height 0.30 \
  --left-leg -10 0.22 --right-leg 10 0.26 --command 0 0 0.22 \
  --output /tmp/actor_pose.csv
```
