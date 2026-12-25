# Genesis 环境框架

`env.py` 是唯一环境，保留 locomotion 的场景、控制、物理状态、传感器、
观测、命令采样、终止、奖励和课程。不再按任务分配并行环境，`src` 不依赖 `src_old`。

## 组件职责

| 所有者 | 接口 | 自有状态 |
| --- | --- | --- |
| env | `reset()`、`step(actions)`、`_resample_commands(mask)` | 物理状态、locomotion 奖励与回合统计 |
| recovery | `sample_reset_pose(...)`、`reset(env, mask)`、`update(env)` | 姿态模板/采样编号、`RecoveryBuffers`、`RecoveryRewards` |
| jump | `on_resample(env, mask)`、`update(env)`、`apply_commands(commands)` | `JumpBuffers`、`JumpRewards` |
| terrain_cross | `reset(env, mask)`、`update(env)`、`compute_rewards()` | 各地形的 `TerrainCrossBuffers`、`TerrainCrossRewards` 与分组指标 |

`configuration.py` 提供环境的 locomotion 命令/重置配置方法，`rewards.py`
提供 locomotion 奖励项。`reward_buffer.py` 只复用结算和累计逻辑；env、recovery、
jump、terrain_cross 各自创建实例，不共享奖励 buffer 或回合累计。

### 策略应用延迟（Policy-to-Apply Delay）

`control_dt` 是策略周期，默认为 10 ms（100 Hz）。底层控制与物理子步都是 1 ms（1000 Hz），因此每次 `env.step(action)` 默认发布一条新动作并执行 10 个底层拍。

`simulate_action_latency` 默认开启，`action_delay_substeps` 默认为 `[3, 7]`。Actor 每发布一条动作，就为每个环境独立均匀采样一次整数延迟，含上下界。到期时底层同时读取该动作的腿和轮分量，并持续使用到下一条动作到期。若两条动作同时到期则使用较新的动作，迟到的旧动作不会覆盖已应用的新动作。`[5, 5]` 固定为 5 ms，`[0, 0]` 或关闭延迟时在第一底层拍应用。旧存档开启延迟但缺少范围时，沿用一个策略周期的延迟。 [动作队列](action_delay.py)

### 执行器延迟（Actuator Delay）和力矩响应

底层控制器每 1 ms 根据已应用的动作目标和当前关节反馈计算 `tau_ref`。腿使用位置 PD，轮使用速度 P。`FirstOrderDCMotor` 在内部延迟 `tau_ref`，然后乘以 `torque_scale`，按当前转速和力矩上限进行四象限限幅，再以 `tau_fdb += (限幅后的力矩 − tau_fdb) × (1 − exp(−dt / T))` 更新并施加力矩。纯延迟结束后的第一个可用底层拍开始更新力矩，非整毫秒的配置向上取整到下一拍。关节摩擦、阻尼和 armature 由机器人 MJCF 及物理求解器处理。 [电机实现](motor.py)

下列为新训练的标称值，力矩和转速均以关节输出轴为基准。 [默认配置](config.py)

| 参数 | 腿部关节 | 车轮 |
| --- | --- | --- |
| 执行器纯延迟 `*_actuator_delay_s` | 4.776 ms（5 拍） | 0.227 ms（1 拍） |
| 力矩时间常数 `*_torque_time_constant_s` | 12 ms（0.012 s） | 3.6 ms（0.0036 s） |
| 堵转力矩 `stall_torque_nm` | 40 N·m | 5.2008 N·m |
| 空载转速 `no_load_speed_rpm` | 160 rpm | 约 596.4 rpm |
| 电流对应的力矩上限 `*_force_limit` | 40 N·m | 5 N·m |
| 力矩倍率 `torque_scale` | 1.0 | 1.0 |

在 `env_cfg.joint_dc_motor` 和 `env_cfg.wheel_dc_motor` 中设置堵转力矩、空载转速和力矩倍率，可使用标量或按 `joint_names` / `wheel_names` 排列的逐关节数值。车轮参数按 15.76 的减速比折算，运行时将空载转速换算为 rad/s，也支持读取旧存档的 `no_load_speed_rad_s`。

`joint_actuator_delay_s` 和 `wheel_actuator_delay_s` 可分别设置。时间常数为 `0` 时，延迟到期后直接施加限幅后的力矩。纯延迟和时间常数都为 `0` 且未配置直流电机参数时，该组使用 Genesis 内置控制。旧存档缺少纯延迟字段时默认为 `0`。

例如，策略应用延迟为 4 拍、执行器纯延迟为 3 ms 时，`t=0` 发布的动作在 `t=4 ms` 进入底层控制器，对应 `tau_ref` 在 `t=7 ms` 开始影响 `tau_fdb`。复位时清空所选环境的动作队列和参考力矩历史，并将输出力矩归零。

- 新训练和默认续训使用当前环境配置。续训时可用 `--resume-config saved` 读取存档中的环境配置。 [训练入口](train.py)
- 手动与自动评估及 Actor Probe 默认使用 checkpoint 同目录的 `cfgs.pkl`。训练、评估和 Actor Probe 均可用 `--action-delay-substeps MIN MAX` 设置策略延迟，并用 `--joint-actuator-delay-s` 和 `--wheel-actuator-delay-s` 分别覆盖执行器延迟。 [评估入口](eval.py) · [Actor Probe](../../tools/actor_probe/README.md)

### 随机观测延迟

`obs_cfg.obs_delay_substeps` 配置 actor 观测延迟的整数范围，含上下界，默认 `[0, 0]`。
每个环境每个控制周期独立均匀采样，读取对应物理步的完整观测。按默认物理步长，`[1, 2]` 对应 1 或 2 ms，`[2, 2]` 固定为 2 ms。
训练默认关闭，可将 `obs_cfg.random_delay` 设为 `True`，或使用 `--obs-delay-substeps 1 2` 同时配置范围并开启。
`--obs-delay` 使用配置范围，`--no-obs-delay` 显式关闭。复位时用新回合的初始观测填充历史，critic 和 `src.genesis.eval` 使用当前拍观测。
子步观测使用该子步的角速度和机身姿态，以及最近一次发布的 ToF 测距。

### IMU 观测噪声

`env_cfg.randomization.sensors.imu` 中的 `gyro_noise`、`gyro_bias` 和 `gyro_random_walk` 控制角速度误差。重力投影由机身姿态直接计算，actor 在采集每帧观测时对各轴独立叠加零均值高斯噪声。`gravity_noise` 是无量纲标准差，默认 `0.02`，也可按 XYZ 三轴配置。实际标准差乘以当前课程的 `sensor_noise.strength`。关闭传感器噪声时，actor 使用原始投影。critic、奖励和终止判断始终使用真值。

### 气弹簧

`q` 为 `left_spring2_joint` / `right_spring2_joint` 的滑动位移（m）。
新版 `ngxy_infantry_v1` 的两侧滑块沿负轴伸出，压缩行程为 `s = 0.054 + q`，
施加到滑动关节的力为 `-F`。关节零位对应 54 mm 压缩。
`s < 0` 时气弹簧力为 0 N。`s ≥ 0` 时取 `x = min(s, 0.0675)`，
默认标称力为 `F = 400 + 2857.14*x` N。
关节零位的标称力约为 554.29 N，压缩行程为 0 时为 400 N。
机械关节限位由物理求解器按 MJCF 定义处理。

配置中的 `gas_spring_preload_force`、`gas_spring_stiffness`、
`gas_spring_quadratic_stiffness` 分别对应常数项、一次项和二次项；
`gas_spring_damping` 默认为 0，启用后在 `s ≥ 0` 时从 `F` 中减去阻尼系数乘以沿伸长方向的速度。
域随机化支持上述四项，二次项倍率默认固定为 1。
Genesis 训练、评估、悬挂调试与 `tools/sysid/` 的左右腿辨识共用
`assets/robot/gas_spring.py` 中的标称参数。

### 悬挂调试

运行 `.venv/bin/python -m src.genesis.show`，基座固定在距地面 1 m 处，关节从 MJCF 的默认姿态开始。面板中的重置按钮恢复该姿态和初始电机目标。
悬挂调试读取训练配置中的控制增益和固定力矩上限，面板目标通过 Genesis 内置的位置、速度或力矩接口直接下发。 [悬挂调试实现](show.py)

### SysID 离线回放与调参

左腿、右腿和双轮都使用辨识时的 MuJoCo 模型回放。命令、CSV 格式和交互控件见 [SysID 回放说明](../../tools/sysid/SERIAL_README.md#回放闭环日志)。
单电机辨识将结果写入 `identified_params.yaml`。按电机组将 `actuator.delay_s` 填入 `*_actuator_delay_s`、`actuator.time_constant` 填入 `*_torque_time_constant_s`、`actuator.torque_scale` 填入 `*_dc_motor.torque_scale`。实车策略延迟单独用 Actor 发布和底层读取的时间戳差标定。 [单电机辨识](../../tools/sysid/README.md#单电机)

### Terrain cross 越障

`tasks/terrain_cross/` 与 jump/recovery 一样分为 `config.py`、`buffers.py`、`rewards.py`、`task.py`。
`env_cfg.terrain_cross` 配置越障判定和各类地形的奖励；平地继续执行普通 locomotion。
`env.terrain_cross.buffers["stairs"]` 等字典项分别保存该类地形的逐环境状态，
包括分配、开始/活动、起点/终点、最远归一化进度、连续支撑、耗时和最终结果。
同类地形共用复位、命令和奖励配置，各地块保留自己的几何终点；结果同时按地形及“地形＋等级”统计。

只有平地按 recovery 概率选择姿态池，并使用普通命令与 jump。
特殊地形使用默认关节姿态，roll/pitch 和初速度归零，按各地形的 `reset` 配置出生：

```python
terrain = configs["env_cfg"]["terrain_cross"]["terrains"]["stairs"]
terrain["reset"] = {
    "distance_range_m": [0.8, 1.2],  # 基座到障碍起点沿 x 的距离，m。
    "yaw_range_deg": [-5.0, 5.0],    # 相对 +x 朝向，度。
    "base_height_m": 0.11,          # 相对出生点地面的基座高度。
}
terrain["commands"] = {
    "lin_vel_range": [0.5, 1.0],
    "ang_vel_range": [0.0, 0.0],
    "base_height_range": [0.11, 0.17],
}
```

出生点 `x = 地块中心 x + 障碍起点 x - 采样距离`，y 位于地块中线；默认姿态叠加采样 yaw。
这些参数覆盖普通课程的复位扰动；即使 recovery 概率为 1，特殊地形仍保持默认姿态。
所有特殊地形只在 reset 时采样一次独立命令，整回合跳过周期重采样，优先于普通课程和 jump，
训练时键盘命令或即时跳跃也不能覆盖；eval 手动控制使用键盘命令，自动控制中按 J 可临时接管 jump，结束后恢复地形命令。成功后仍保持地形命令，直到物理回合结束。
特殊地形仅在物理 reset 时按 `commands.standing_probability` 抽取停车回合；
默认 `None` 表示跟随全局 `standing_probability` 课程，也可以为某类地形单独配置概率。
ToF 启用时，只有停车回合按前向射线安装位置、出生高度与 yaw 自动计算出生距离：
光心在边缘前、假想平地落点在边缘后，两侧保留 `reset.standing_tof_margin_m`（默认 2 cm）。
默认安装和出生高度下基座距边缘约 0.30–0.35 m，普通越障仍使用 `distance_range_m` 保留助跑距离。
如果安装、量程或 yaw 使该距离区间不存在，会报错；关闭 ToF 时沿用普通出生范围。
停车回合线速度和偏航速度命令为 0，高度命令只采样一次，
整个回合跳过周期命令重采样；到下次物理 reset 才重新决定停车或越障。
停车回合只使用基础奖励，不计入越障尝试、失败或难度课程；回合日志记录 `terrain_cross/<地形>/parking`。
课程可通过 `targets.terrain_cross.terrains.<地形名>.reset/commands` 覆盖这些范围，
均在下次 reset 生效。各地形共享现有 locomotion 基础奖励。
速度跟踪门控由各地形的 `tracking_gate` 独立配置：当前默认高度误差 5 cm 内全开、
8 cm 时降至保底；倾角 5° 内全开、30° 时降至保底，`floor=0.30`。
平地仍使用全局 `tracking_gate` 课程，收紧平地容差不会影响特殊地形；
特殊地形通关后继续使用该地形门控，直到物理 reset。
课程可通过 `targets.terrain_cross.terrains.<地形名>.tracking_gate` 局部覆盖，下一控制步生效。
双轮都越过几何终点加 `finish_distance_m`（默认 0.3 m），在所属地块内连续双轮支撑
`success_hold_s`（默认 0.2 s），机身无接触且倾角不超过 `max_tilt_deg`（默认 30°）即完成。
梯形波的几何终点为经过一次下坡、低平台、上坡后的下一个高平台起点。
成功后继续当前物理回合；未完成就终止或 timeout 则计失败。每次越障只结算一次结果。

各地形奖励叠加在当前 locomotion/jump 的奖励上，默认权重为：

```python
configs["env_cfg"]["terrain_cross"]["terrains"]["stairs"]["reward_scales"] = {
    "progress": 5.0,   # 只奖励新增最远进度，整段累计最多 5；往返不能重复刷分。
    "success": 50.0,   # 完成时结算一次。
    "failure": -10.0,  # 未完成就结束时结算一次。
    "task_lateral": -1.0,  # 相对出生航向参考线的横向距离平方。
    "task_heading": -0.5,  # 航向误差 1 - cos(yaw_error)。
}
```

前三项按增量/事件结算，不乘 dt；横向与航向惩罚仅在越障活动期间按 dt 积分。
参考线在 reset 时按出生位置和 yaw 固定，部分 reset 不影响其他环境。
速度跟踪、平衡、动作平滑和碰撞等继续使用现有 locomotion 奖励，避免重复配置计分。
可在 `TerrainCrossRewards` 中新增特殊奖励函数，
或在某类地形的 `reward_scales` 中显式配置 env 的共享奖励项。
课程可通过 `targets.terrain_cross.terrains.<地形名>.reward_scales` 覆盖对应权重。
每轮 PPO 输出 `terrain_cross/<地形名>/attempts`、`completed`、`success_rate`、`failure_rate` 等，
同类地形的各难度合并统计，不按 level 单独输出。回合日志另记录该地形的奖励累计、
最大进度和耗时；成功率只统计已结束的尝试。
checkpoint 保存各地形奖励权重、当前难度和未满判定窗口的累计样本，加载后物理回合和运行 buffer 按统一 reset 流程重建。

### Reset 恢复

1. env 按当前课程的 reset 范围采样位置、姿态扰动和速度，再按 recovery 概率决定是否使用 JSON 模板。
2. env 将模板与扰动组合、适配当前地形，校正穿地后写入初始物理状态和传感器状态。
3. env 清空 jump，调用 `recovery.reset(env, mask)`。
4. 命中姿态池的环境进入 recovery，覆盖命令为零速度和起身高度；未命中时直接进入 locomotion。
5. 站稳完成的这一步结算 recovery 奖励；下一步恢复 locomotion 命令，不重置物理状态或策略记忆。

恢复期间允许倾倒与机身接触，恢复超时或求解器错误仍终止回合。
recovery 的 `config.py` 中，`NGXY_RESET_POSE_FILES` 指定当前模型在 `reset_pos/ngxy_infantry_v1/` 内的姿态清单。
创建配置时将 JSON 读入 `recovery.reset_pos.pose_pool`，存档后 reset 只采样数值模板，
不再读取文件。每个待 reset 的环境独立进行概率采样，命中后再从池中均匀选取模板。
未命中时使用 env 默认朝向、关节位置及原始 `reset_ranges`，采样编号为 `-1`，也不进行快照穿地校正。
只更新本次 reset 环境的采样编号。

`recovery.reset_pos.probability` 默认 `0`，课程通过 `targets.recovery.probability` 调整。
`0` 全部默认复位并直接进入 locomotion，`1` 全部从姿态池复位并执行恢复。

命中姿态池时，模板与 `reset_ranges` 按以下规则组合：

| 数据 | 组合规则 |
| --- | --- |
| base 位置 | `JSON 位置 + base_init_pos_range 采样值 - reference_base_pos`，再叠加地形中心/高度 |
| base 朝向 | JSON 四元数上叠加 `base_init_rpy_offset_range_deg` 的局部旋转 |
| base 速度 | 从 `base_init_lin_vel_range` / `base_init_ang_vel_range` 采样 |
| 关节位置 | 完整还原 JSON 中的电机、被动关节、轮子和弹簧位置 |

当前模型使用 `reference_base_pos=[0, 0, 0.11]`。范围 `[0.11, 0.11]` 保留 JSON 高度，
范围 `[0.11, 0.13]` 在 JSON 高度上增加 `0~0.02 m`。
姿态范围全零时保留 JSON 朝向。位置和姿态扰动后如碰撞体穿地，只向上修正高度，
`clearance_m=None` 可关闭此校正。

课程切换后，下次 reset 自动使用最新概率和范围。概率为 0 或将 `reset_pos` 设为 `None` 时，
初始姿态继续由 env 的 `base_init_*`、`default_joint_pos` 和 `reset_joint_pos` 决定。

### Jump 命令输入

1. env 在控制步内判断命令重采样时间，先采样新的 locomotion 命令。
2. `jump.on_resample` 消费请求或按概率选择 jump 和模式，无角速度门控。命中后保持本次采样的 `vx`，将 yaw 设为 0、高度设为 `jump_height_reference.min_distance_m`；未命中时直接使用新命令。
3. 在当前 8 s 命令窗口末尾留出完整 jump 周期：默认先直行 6.9 s，最后 1.1 s 执行 jump。recovery 完成后的重采样也对齐下一固定采样边界，剩余时间不足时下一控制步开始输入。准备阶段 jump 模式与相位为零，使用 locomotion 奖励。
4. 到时才输入模式 one-hot、相位编码与高度轨迹，保持准备阶段的 `vx` 和零 yaw；模式输入分别持续 0.6/0.8 s，jump 周期结束后恢复直行命令，并在采样边界正常重采样。

`jump.request(mask, mode=0)` 只排队，下一次命令重采样时安排在窗口末尾触发。
`jump.trigger(mask, mode=0)` 立即开始跳跃并缓存当前 locomotion 命令，恢复或跳跃中的行忽略请求。
eval 的 J 使用 `jump.trigger(mask, mode=0, restart=True)`：每次按下都立即从第 0 步重新输入当前所选模式，
不受恢复状态、已有跳跃或特殊地形限制；打断恢复，使用当前键盘 locomotion 命令，保留物理状态和策略记忆。
reset 不触发 jump，并清除待执行的跳跃；准备、恢复或跳跃执行中不接受新的命令采样覆盖。
常规命令重采样仍按回合内的固定周期触发。jump 结束恰好遇到采样边界时，本拍正常采样下一窗口命令。

jump buffer 保留起跳/落地历史、连续与累计腾空计数、奖励峰值及追回状态。
`rebound_seen` 记录首次落地后再次双轮离地，直到本次 jump 重置，供二次起跳相关奖励读取。
轮心位置、当前成功结果和冲击速度按需计算；模式与相位观测直接由当前状态生成。
跳跃开始时缓存准备阶段的直行命令，供 jump 结束后使用。

每个控制步只结算实际执行阶段的奖励：recovery、jump 或 locomotion。
组件完成的最后一步仍归该组件，奖励先结算，再发布下一步命令。
全量与局部 reset 均按 mask 清理各自的 buffer 和奖励累计。

### 旧奖励初步适配

recovery 沿用旧版起身奖励的形状和默认权重，保留新框架已有的六个简称：
`height`、`balance`、`leg_angle`、`success`、`speed`、`failure`。
补回轮底离地距离、翻倒时的轮支撑力、速度跟踪、腿部对称、关节速度、
动作平滑、轮子离地和机身接触奖励。完成起身后的静止跟踪由 locomotion 负责。
当前没有旧版动态释放标记，因此不接入“动态释放至首次落地期间免除离地惩罚”的分支。

jump 先迁入旧版平地跳的奖励公式、默认权重和参数，权重位于
`tasks/jump/config.py:get_reward_cfg()`：

| 阶段 | 奖励与状态 |
| --- | --- |
| 起跳 | 支撑力、向上速度、最后支撑拍的起跳速度、连续腾空资格事件 |
| 腾空 | 首次合格腾空峰值、增量高度进度、缺高/超高、离地间隙、姿态/腿角和空转轮速 |
| 落地 | 首次任意轮/机身触地前的竖直速度、三轴加速度、软着陆和落地稳定奖励 |
| 结果 | 合格腾空达到高度门槛的一次性成功、失效或窗口结束未成功时的一次性失败 |

高度以每次触发 jump 时的当地地面为固定基准。当前模型的 base 目标为 `0.34/0.52 m`，
base 和轮底的成功门槛分别为 `0.32/0.52 m` 和 `0.22/0.42 m`。起跳前后使用
`0.11–0.29 m` 的基座到轮底距离轨迹。达到高度门槛即可记录成功。软着陆和落地稳定奖励独立结算。
落地后站高和二次腾空不能补成绩。
`JumpRewardState` 保存连续腾空资格与峰值；倾角超限或 env 物理终止会撤销已认可的峰值，
追回已发高度进度和成功奖励，并补齐已结算的缺高惩罚。成功奖励只撤回一次，
最终统计按跳跃窗口结束或回合终止时的有效结果计算。过倾阈值由 `jump_max_tilt_deg` 配置。

结果事件在 env 判断本拍终止后、reset 前结算。它们用于奖励，保持现有 env 终止规则；
窗口结束后仍返回 locomotion，奖励中的成功或失败不额外 reset。
台阶几何、助跑、落台判定和按地形分组的权重暂未迁入。

共享物理奖励可以复用 env 的计算函数；每个组件仍拥有独立的权重、输出和回合累计。
jump 权重支持标量或按 `JUMP_20/JUMP_40` 排列的列表。
奖励形状按物理量配置：`height_sigma`、`tilt_sigma`、`lin_vel_sigma`、`vertical_vel_sigma`、
`ang_vel_sigma` 和 `flight_leg_angle_limit_deg`。飞行/落地共用姿态尺度，yaw 跟踪/落地角速度
共用角速度尺度；sigma 是指数分母，单位与对应误差平方一致。未启用的收腿奖励及其参数已移除。
缩放沿用旧版：recovery 的成功、速度和失败事件不乘 `dt`；jump 只有 `death` 不乘 `dt`，
其余项（包括起跳、成功和失败事件）均乘 `dt`，避免迁移后事件奖励放大 100 倍。

所有特殊地形的静止命令统一使用 locomotion 奖励与跟踪门控，不使用各地形的行进权重，
也不结算越障附加奖励（包括独立的落地稳定窗口）。公共静止权重位于
`tasks/terrain_cross/config.py` 的 `TERRAIN_REWARD_OVERRIDES["standing"]`，默认留空：
未列出的项实时继承 locomotion 当前课程权重；填入同名项即可对所有特殊地形统一覆盖，
例如 `"base_balance": -20.0`，权重 `0.0` 表示关闭。平地不受该配置影响。
课程可通过 `terrain_cross.standing_reward_scales` 更新覆盖，覆盖值随组件状态保存和恢复。

stairs_up 的 `stairs_up_wheel_support` 是双轮台面支撑奖励：两轮都在入口之后的
升高台阶面上产生超过接触阈值的向上法向支撑力时取 1，允许分别位于不同级台阶。
入口前地面、仅单轮上台、撞立面或墙面摩擦不计；机身接触、失败和静止命令不计。
默认权重为 `5.0`，逐拍按 `dt` 累计，越障结束后停止；权重位于
`TERRAIN_REWARD_OVERRIDES["stairs_up"]`，台面高度容差复用 `wheel_wall_force.surface_tolerance_m`。

stairs_up 的 `stairs_up_wheel_airborne` 在非静止命令、有效越障且机身无接触时生效：
先有轮子支撑，再首次双轮失去地面支撑时奖励一次，每回合最多一次，reset 后重新计奖。
任一轮仍有地面支撑时不触发；撞台阶立面和墙面摩擦不算地面支撑，出生腾空不计奖。
该项不乘 `dt`，默认权重为 `5.0`，位于 `tasks/terrain_cross/config.py`。

stairs_up 的 `stairs_up_leg_retraction` 仅在非静止命令下生效：baselink 首次越过
台阶入口且位于台面上方时，固定双腿虚拟腿长的平均值作为基准。此后只奖励平均
腿长缩短量的新纪录，入台前收腿不计，反复伸缩或退出再进入不能重复领取。
每回合累计缩腿量上限为所属地块的一级台阶高度，reset 后重新记录；越障结束后停止计分。
该项不乘 `dt`，默认权重为 `50.0`，位于 `tasks/terrain_cross/config.py`。
`stairs_up_wheel_wall_force` 在双轮都无地面支撑时，惩罚两轮对各级台阶竖直面的
法向力之和（N），默认权重 `-1.0`，按 `dt` 积分。支撑由非立面接触的向上法向力判定，
任一轮有地面支撑即关闭该项；撞墙接触和墙面摩擦不视为地面支撑。
立面筛选由 stairs_up 的 `wheel_wall_force.normal_x_min/surface_tolerance_m` 配置。

`platform_ridge_up` 同样启用双轮台面支撑、首次双轮离地、入台后缩腿和腾空撞立面四项奖励，
名称依次为 `platform_ridge_up_wheel_support/wheel_airborne/leg_retraction/wheel_wall_force`。
默认权重与当前 stairs_up 一致，为 `5.0/5.0/200.0/-0.05`，可在
`TERRAIN_REWARD_OVERRIDES["platform_ridge_up"]` 独立调整，支撑与撞立面按 `dt` 积分，
离地与缩腿不乘 `dt`。入口低平台已移除，其原位置为平地；窄凸台和后方平台的位置、高度保持不变。
支撑覆盖窄凸台和后方平台的真实顶面，允许双轮位于不同台面；
撞立面只计算各段实际外露的高度范围，任一轮有地面支撑时关闭。
缩腿基准在 baselink 首次越过凸台入口且位于台面上方时固定，每回合累计上限为凸台高度。
事件防重复、部分 reset、静止命令和越障结束的计分规则与 stairs_up 相同；接触容差使用本地形的
`wheel_wall_force.normal_x_min/surface_tolerance_m`。

## 配置与入口

训练默认只构建当前课程中正权重的地形类型，并为这些类型预建各难度等级，按成功率调级。
前期只有平地时只创建一块平地；未来课程需要的类型仍须列入 `env_cfg.terrain.tiles`，初始权重可设为零。
类型集合变化时，在完整 PPO 更新结束后释放旧场景、构建新场景，再继续训练；只调整比例不重建。
模型、优化器、全局轮数、地形难度和奖励配置保留，所有物理回合与 GRU 状态重置。
从 checkpoint 续训时直接按对应轮数构建地形。`train_cfg.stage_terrain_build=False` 可恢复一次预建全部类型。
在 `config.py` 的 `env_cfg.terrain` 中配置：

```python
"terrain": {
    **default_terrain_cfg("mixture"),
    "curriculum": {
        "enabled": True,
        "min_completed": 100,
        "promote_threshold": 0.95,
        "demote_threshold": 0.1,
    },
    "tiles": [
        {"preset": "plane", "difficulty": 0, "weight": 0.5},
        {"preset": "stairs", "difficulty": 0, "weight": 0.2},
        {"preset": "stairs_up", "difficulty": 0, "weight": 0.1},
        {"preset": "slope_up", "difficulty": 0, "weight": 0.2},
    ],
}
```

地块共用 `tile_size`，沿 y 排列，行进方向保持 +x；每次构建场景时创建参与类型的所有 `LEVELS`。
tile 的 `difficulty` 为初始等级。每个待 reset 环境先按权重选类型，再选择该类型的当前目标等级；
零权重类型不采样，权重无需总和为 1，增加等级数不改变类型比例。
出生位置叠加地块中心和当地地面高度；高度查询也供 reward、recovery 和 ToF 使用。
接近所属地块边界时按 timeout 复位，局部 reset 只更新选中环境。
拼盘中的 plane 使用有限 Box，单地形 `default_terrain_cfg("plane")` 保持无限 Plane。
每轮 PPO 结束时，各地形独立累计当前等级的已完成越障结果；满 100 次后，按
`env_cfg.terrain.curriculum` 中的成功率阈值升降级，其余保持不变；判定后清空该窗口，等级限制在对应 `LEVELS` 内。
尚未结束的尝试不计失败，未通关的终止/timeout 计失败。旧等级回合完成后仍按原等级记录指标，
不进入新等级的判定窗口。升降级只修改后续 reset 的出生地块，运行中的机器人和碰撞几何保持原样。
多 GPU 在调级前汇总完成/成功数，保持相同目标等级；eval 的单地形 `--difficulty` 保持固定。
TensorBoard 的 `terrain_cross/<地形>/...` 记录该地形所有难度的汇总结果，
`terrain_curriculum/<地形>/level` 和 `window_completed` 记录目标等级与当前窗口样本数。
设置 `curriculum.enabled=False` 可只创建指定 `difficulty` 的固定地形；自动课程每种类型配置一项即可。
需要覆盖某一块的几何参数时，在该 tile 中添加 `parameters` 字典，其优先于 `difficulty`。
难度表随配置存档；当前配置要求显式 `preset`，不再迁移 `flat` 或忽略旧字段。

总课程通过 `targets.terrain_weights` 控制类型占比，`tiles[].weight` 作为未启用总课程时的默认权重。
默认日程如下，数值为每次 reset 的目标采样概率；类型集合变化时会统一重置回合：

| PPO 轮数 | plane | stairs | stairs_up | slope_up | slope_down | square_wave | platform_ridge_down | platform_ridge_up |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0～6999 | 100% | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 7000～7499 | 60% | 10% | 0 | 10% | 10% | 10% | 0 | 0 |
| 7500～7999 | 60% | 5% | 10% | 10% | 5% | 0 | 10% | 0 |
| 8000 起 | 55% | 5% | 10% | 10% | 5% | 0 | 10% | 5% |

```python
"targets": {
    "terrain_weights": {"plane": 0.8, "stairs": 0.1, "stairs_up": 0.05, "slope_up": 0.05},
}
```

首次设置 `{"plane": 1.0}` 即屏蔽所有特殊地形；后续阶段遵循课程的累计覆盖语义，
关闭已开启的类型需显式写 0。零权重类型不加入当前场景，后期启用时重建场景；重新启用时保留已学习的难度等级。
仅比例变化时只影响后续 reset，当前各类环境数量会随回合结束逐步接近目标比例；类型变化时重建并统一 reset。
在课程中启用新地形前，必须先将其加入 `env_cfg.terrain.tiles`；仅设置 `terrain_weights` 不会创建地形。
启动时检查所有已启用课程阶段，正权重类型缺少 tile 时会报出阶段名、轮次和缺失类型；运行时设置权重也会校验。
`--resume` 默认使用当前配置（`--resume-config current`）；使用 `--resume-config saved` 可选择原运行保存的配置。
续训按保存轮次恢复阶段占比，单地形 eval 保持 `--terrain` 指定地形。
TensorBoard 的 `terrain_sampling/<地形>/probability` 记录当前目标比例。

两个组件默认概率均为 0，不使用命令行开关或单独的 `enabled` 字段。
在 `config.py` 的课程阶段 `targets` 中配置：

```python
"targets": {
    "recovery": {"probability": 0.2},  # reset 时 20% 从姿态池复位并恢复
    "jump": {"probability": 0.1},      # 命令重采样时 10% 插入跳跃
    "reset_ranges": {...},
}
```

未在后续阶段覆盖的概率继承上一阶段。设回 0 只关闭后续触发，当前恢复/跳跃继续完成。
初始化、续训和评估会应用对应轮次的课程概率，组件在启动时预先创建，无需重建场景。
`jump.request(...)` 是显式请求接口，不受自动采样概率限制。

指定姿态文件的子集：

```python
from src.genesis.tasks.recovery.config import get_reset_pos_cfg

env_cfg = configs["env_cfg"]
env_cfg["recovery"]["reset_pos"] = get_reset_pos_cfg(
    ["ngxy_infantry_v1/pose_leg_bb.json", "ngxy_infantry_v1/pose_leg_bf.json"],
    reference_height_m=env_cfg["standing_height_m"],
)
```

```bash
python -m src.genesis.train
python -m src.genesis.eval --exp-name wheel_leg_infantry
```

eval 的可视化窗口支持方向键控制速度/转向、PgUp/PgDn 调整高度、Space 停止，
`1/2` 选择 `JUMP_20/JUMP_40`（默认 20 cm），`J` 立即跳跃。
跳跃期间保留起跳时的前向速度，结束后恢复键盘命令；恢复或跳跃期间重复按 `J` 不排队。
平地的 `R` 从 checkpoint 保存的姿态池随机复位并执行 recovery，`Backspace` 跳过姿态池使用普通复位，
两者均清空策略记忆，且不会修改后续自动复位的课程概率。未配置姿态池时 `R` 输出提示。
完成起身后自动回到 locomotion；特殊地形两种复位都使用其默认姿态和出生配置。`Enter` 重新聚焦机器人。

当前框架标记为 `ngxy_infantry_v1`，checkpoint 的环境状态保存在 `infos.infantry_env`。
评估、续训和 ONNX 导出读取 checkpoint 同目录的 `cfgs.pkl`。
`--load-weight` 加载 checkpoint 的 actor/critic 权重及归一化统计，按当前配置启动新训练，优化器和课程从头开始。
由 `cfgs.pkl` 识别的旧固定缩放策略会在加载前报错。

部署时按 `WheelLegInfantryEnv._update_observations` 的顺序构建 actor 输入。IMU、关节、车轮、腿长和
速度/偏航/高度指令使用原单位，归一化由 checkpoint 中的 `obs_normalization` 完成。导出的 ONNX
包含这组统计并输出策略动作。仿真中的动作延迟和力矩响应由环境处理。
GRU 部署时每步将 `h_out` 传给下一步的 `h_in`，首次推理及回合重置时清零。

```bash
python tools/export_onnx.py --exp-name wheel_leg_infantry
```

`--resume-config saved` 恢复 checkpoint 的奖励权重，再应用对应课程；
`--resume-config current` 使用当前配置和课程的权重，不被 checkpoint 中的旧权重覆盖。
关闭 ToF 时，actor 为 33 维，critic 为 57 维。两者的前三维为 IMU 角速度，随后三维为重力投影。
使用线加速度训练的 checkpoint 输入维度与当前环境不兼容。
同时启用 `tof.enabled` 和 `tof.include_in_observation` 后，actor/critic 从启动起固定保留测距通道。
4 个传感器、1 帧历史时各增加 4 维。
测距和历史按 `update_hz` 持续更新，距离按各传感器的参考距离处理。课程阶段的
`targets.tof.enabled` 控制提供当前历史或全零，切换时保持观测维度和回合状态。

每轮 PPO 输出 recovery 的尝试/完成次数和成功率，以及按模式划分的 jump 成功率、
失败率和失效率。成功率分母只包含本轮结束的尝试，仍在执行的尝试不计失败。
`termination/*` 分别记录倾倒、机身/腿部接触、求解器错误、恢复超时、时间及边界截断；
物理失败原因可能同时命中。各组件独立持有计数，不影响奖励 buffer 或回合累计。

训练前验证（在项目根目录运行，CPU 短训练只临时修改内存中的验证配置）：

```bash
.venv/bin/python -m unittest discover -s tests/genesis -p test_training_readiness.py -v
.venv/bin/python -m unittest discover -s tests/genesis -p test_terrain_sampling.py -v
NGXY_TERRAIN_SMOKE=1 .venv/bin/python -m unittest discover -s tests/genesis -p test_terrain_sampling.py -v
.venv/bin/python -m unittest discover -s tests/genesis -p test_terrain_cross.py -v
NGXY_TERRAIN_CROSS_SMOKE=1 .venv/bin/python -m unittest discover -s tests/genesis -p test_terrain_cross.py -v
NGXY_TERRAIN_COMMANDS_SMOKE=1 .venv/bin/python -m unittest discover -s tests/genesis -p test_terrain_commands.py -v
NGXY_TERRAIN_DIFFICULTY_SMOKE=1 .venv/bin/python -m unittest discover -s tests/genesis -p test_terrain_difficulty.py -v
NGXY_TERRAIN_WEIGHTS_SMOKE=1 .venv/bin/python -m unittest discover -s tests/genesis -p test_terrain_weights.py -v
.venv/bin/python -m tests.genesis.smoke_training
```

当前 recovery/jump 提供接入框架、完整姿态模板复位及起身/平地跳奖励适配。
旧版动态释放、难度筛选、台阶助跑和地形分配等专用逻辑保留在 `src_old`。
