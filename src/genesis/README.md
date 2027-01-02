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

`simulate_action_latency` 默认开启，`action_delay_substeps` 默认为 `[1, 3]`。Actor 每发布一条动作，就为每个环境独立均匀采样一次整数延迟，含上下界。到期时底层同时读取该动作的腿和轮分量，并持续使用到下一条动作到期。若两条动作同时到期则使用较新的动作，迟到的旧动作不会覆盖已应用的新动作。`[5, 5]` 固定为 5 ms，`[0, 0]` 或关闭延迟时在第一底层拍应用。旧存档开启延迟但缺少范围时，沿用一个策略周期的延迟。 [动作队列](action_delay.py)

### 执行器延迟（Actuator Delay）和力矩响应

底层控制器每 1 ms 根据已应用的动作目标和当前关节反馈计算 `tau_ref`。腿使用位置 PD，轮使用速度 P。`FirstOrderDCMotor` 在内部延迟 `tau_ref`，然后乘以 `torque_scale`，按当前转速和力矩上限进行四象限限幅，再以 `tau_fdb += (限幅后的力矩 − tau_fdb) × (1 − exp(−dt / T))` 更新并施加力矩。纯延迟结束后的第一个可用底层拍开始更新力矩，非整毫秒的配置向上取整到下一拍。关节摩擦、阻尼和 armature 由机器人 MJCF 及物理求解器处理。 [电机实现](motor.py)

下列为新训练的标称值，力矩和转速均以关节输出轴为基准。 [默认配置](config.py)

| 参数 | 腿部关节 | 车轮 |
| --- | --- | --- |
| 执行器纯延迟 `*_actuator_delay_s` | 2 ms（2 拍） | 0 ms（0 拍） |
| 力矩时间常数 `*_torque_time_constant_s` | 12 ms（0.012 s） | 3.6 ms（0.0036 s） |
| 堵转力矩 `stall_torque_nm` | 40 N·m | 4.5276 N·m |
| 空载转速 `no_load_speed_rpm` | 160 rpm | 约 685.1 rpm |
| 电流对应的力矩上限 `*_force_limit` | 40 N·m | 4.5276 N·m |
| 力矩倍率 `torque_scale` | 1.0 | 1.0 |

在 `env_cfg.joint_dc_motor` 和 `env_cfg.wheel_dc_motor` 中设置堵转力矩、空载转速和力矩倍率，可使用标量或按 `joint_names` / `wheel_names` 排列的逐关节数值。车轮参数按 13.72 的减速比折算，运行时将空载转速换算为 rad/s，也支持读取旧存档的 `no_load_speed_rad_s`。

`joint_actuator_delay_s` 和 `wheel_actuator_delay_s` 可分别设置。时间常数为 `0` 时，延迟到期后直接施加限幅后的力矩。纯延迟和时间常数都为 `0` 且未配置直流电机参数时，该组使用 Genesis 内置控制。旧存档缺少纯延迟字段时默认为 `0`。

例如，策略应用延迟为 4 拍、执行器纯延迟为 3 ms 时，`t=0` 发布的动作在 `t=4 ms` 进入底层控制器，对应 `tau_ref` 在 `t=7 ms` 开始影响 `tau_fdb`。复位时清空所选环境的动作队列和参考力矩历史，并将输出力矩归零。

- 新训练和默认续训使用当前环境配置。续训时可用 `--resume-config saved` 读取存档中的环境配置。 [训练入口](train.py)
- 手动与自动评估及 Actor Probe 默认使用 checkpoint 同目录的 `cfgs.pkl`。训练、评估和 Actor Probe 均可用 `--action-delay-substeps MIN MAX` 设置策略延迟，并用 `--joint-actuator-delay-s` 和 `--wheel-actuator-delay-s` 分别覆盖执行器延迟。 [评估入口](eval.py) · [Actor Probe](../../tools/actor_probe/README.md)

### 电机与主动关节随机化

在 [动力学配置](robust/dynamics_randomization.py) 的 `env_cfg.randomization.dynamics` 下设置。物理复位时只更新被复位的环境，回合内保持不变。下表为课程强度 `domain_rand.strength = 1` 时的默认范围。强度为 0 时使用标称值，中间强度线性插值。

| 配置项 | 默认范围 | 采样方式 |
| --- | --- | --- |
| `motor_strength.ratio_range` | 0.8～1.0 | 六台电机独立，同一台电机的控制增益、力矩上限和堵转力矩共用倍率 |
| `actuator_response.*_time_constant_ratio_range` | 0.8～1.2 | 六台电机独立，腿为 9.6～14.4 ms，轮为 2.88～4.32 ms |
| `actuator_response.*_delay_offset_range_s` | −2～4 ms | 腿、轮两组独立，组内共享，叠加到标称纯延迟后下限为 0 |
| `motor_offset.offset_range` | −0.05～0.05 rad | 四个腿部位置编码器独立，轮速目标不受影响 |
| `active_joints.armature_ratio_range` | 0.7～1.2 | 六个主动关节各自的附加转动惯量倍率 |
| `active_joints.frictionloss_ratio_range` | 0.8～1.2 | 六个主动关节各自的库仑摩擦倍率 |
| `active_joints.damping_ratio_range` | 0.8～1.2 | 六个主动关节各自的黏性阻尼倍率 |

腿部零偏 `δ` 表示编码器读数为零时的物理角度。Actor 读取 `q_true − δ + 位置白噪声`，再减去默认角度，虚拟腿长使用同一份测量。物理控制在动作延迟之后、几何限位之前使用 `q_cmd + δ` 作为目标。未触发限位时，PD 位置误差为 `q_cmd − (q_true − δ)`。位置白噪声只影响 Actor，critic 和奖励继续读取物理真值。手动设置的固定零偏优先于随机采样。

主动关节参数始终以模型初始值为基准，标称为零的参数保持为零。旧配置缺少 `active_joints` 时此组关闭。Genesis 更新附加惯量会重算约束权重，可将 `armature_ratio_range` 设为 `[1.0, 1.0]` 单独跳过这部分开销。`env.domain_rand.diagnostics(i)` 返回环境 `i` 的六维强度和主动关节参数，顺序为左前、左后、右前、右后、左轮、右轮。时间常数分为 `joint_time_constant_s` 和 `wheel_time_constant_s`。

### 随机观测延迟

`obs_cfg.obs_delay_substeps` 配置 actor 观测延迟的整数范围，含上下界，默认 `[0, 0]`。
每个环境每个控制周期独立均匀采样，读取对应物理步的完整观测。按默认物理步长，`[1, 2]` 对应 1 或 2 ms，`[2, 2]` 固定为 2 ms。
训练默认关闭，可将 `obs_cfg.random_delay` 设为 `True`，或使用 `--obs-delay-substeps 1 2` 同时配置范围并开启。
`--obs-delay` 使用配置范围，`--no-obs-delay` 显式关闭。复位时用新回合的初始观测填充历史，critic 和 `src.genesis.eval` 使用当前拍观测。
子步观测使用该子步的角速度和机身姿态，以及最近一次发布的 ToF 测距。

### 编码器速度量化

新训练在 `env_cfg.randomization.sensors` 中为 `joint_vel` 和 `wheel_vel` 设置输出轴分辨率 `resolution_rad_s`。
关节按达妙 12 位速度反馈量化，每格 `90 / 4095` rad/s，2047 码对应静止，量程端点为 ±45 rad/s。
轮速按 3508 电机轴整数 RPM 取最近值，每格为 `2π / (60 × 13.72)` rad/s。

Actor 在原有白噪声之后量化速度，再进入观测延迟。显式关节 PD 和轮速 P 直接量化当前真值，不额外采样白噪声。
电机力矩限幅、critic 和奖励仍读取真值。课程强度只缩放噪声，分辨率保持固定。
关闭传感器或对应通道、将分辨率设为 0、加载缺少该字段的旧配置，均会跳过相应量化。

### IMU 观测噪声

`env_cfg.randomization.sensors.imu` 中的 `gyro_noise`、`gyro_bias` 和 `gyro_random_walk` 控制角速度误差。重力投影由机身姿态直接计算，actor 在采集每帧观测时对各轴独立叠加零均值高斯噪声。`gravity_noise` 是无量纲标准差，默认 `0.02`，也可按 XYZ 三轴配置。实际标准差乘以当前课程的 `sensor_noise.strength`。关闭传感器噪声时，actor 使用原始投影。critic、奖励和终止判断始终使用真值。

### v1 的 rear1 限位与站立高度

整车和单腿模型使用左右 `rear1_link_new.STL`。模型用 `rear2_joint` 的范围
`[-0.092, 0.944] rad` 表示限位块的作用。收腿时限位块先碰到 `front3`，伸腿时先碰到 `rear2`。
按闭链几何计算，髋轴至轮轴在腿平面内的距离约为 130–330 mm。训练观测中的
`leg_length` 由电机角近似计算，最小值约为 143 mm。

车身水平、前后电机均角为零时，伸腿到限位的轮底到 base 距离约为 258 mm。
[控制范围](../../assets/robot/ngxy_infantry_v1/limits.py) 将站立高度指令设为 80–250 mm，
给伸腿预留约 8 mm。普通复位时，平地和特殊地形都将基座放在当地地面上方 80 mm，
电机、从动关节、轮轴和弹簧滑块回到模型零位。轮底初始离地约 1.8 mm，气弹簧仍有 54 mm 预压缩。
日常站立和恢复起身目标为 100 mm。初始站立课程固定 80 mm，后续平地课程的静止样本仍跟踪采样高度。
JUMP_20 用 100 mm 助跑，JUMP_40 用 80 mm 助跑。两档都直接伸腿，腾空后收腿到 80 mm。
以上数值来自刚体几何估算，未计入载荷和装配误差。
从旧模型续训时使用默认的 `--resume-config current`，以载入新高度范围和起身姿态。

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

平地和特殊地形共用 locomotion 课程的 `targets.recovery.probability`。进入越障阶段时沿用上一阶段的概率。
平地沿用 `targets.command_ranges`。特殊地形在 `targets.terrain_cross` 中配置公共范围和单地形覆盖，例如

```python
"terrain_cross": {
    "command_ranges": {
        "lin_vel_range": [0.5, 2.5],
        "ang_vel_range": [0.0, 0.0],
        "base_height_range": [0.08, 0.14],
        "standing_probability": 0.0,
    },
    "terrains": {"stairs": {"commands": {"lin_vel_range": [0.5, 1.0]}}},
}
```

`terrains.<地形>.commands` 优先于公共范围。上台阶（`stairs_up`）和上行平台凸台（`platform_ridge_up`）
默认各有 25% 的回合在最高目标高度原地站立，可分别通过 `commands.standing_probability` 调整。
其他越障地形默认不抽取停车回合。
地形命令只在 reset 时采样一次，起步调整和显式跳跃都沿用这组目标，通关后仍保持到回合结束。
`standing_probability=None` 跟随平地课程，停车与越障共用该次抽样结果。

特殊地形按 `reset.distance_range_m` 在障碍前的地块中线出生，初速度为零。
普通复位使用 `reset.base_height_m` 和 `reset.yaw_range_deg`。恢复复位保留快照高度、横滚、俯仰和关节角，
偏航对准地块 +x。

普通越障回合在复位后原地调整，命中 recovery 时从起身完成后开始调整。
前进速度命令保持为零，高度命令直接使用越障目标。偏航超出容差时，以不超过 1 rad/s 的角速度回正。
实际高度和朝向连续达标后才允许起步，从开始行进时的轮位统计越障进度。途中不再触发调整。
平地、停车回合和手动控制跳过此阶段。

普通行驶上台阶（`stairs_up`）的 `reset.distance_range_m` 为 0.7–2.5 m。
保持最高目标车高，最终前进速度为 1.5–2.0 m/s。每次复位独立抽取等待时间和加速方式，
配置位于 `env_cfg.terrain_cross.terrains.stairs_up.approach`。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `no_wait_probability` | 0.25 | 对齐成功后立即起步的概率 |
| `wait_range_s` | [0.0, 0.8] | 其余回合额外等待秒数，均匀采样 |
| `direct_speed_probability` | 0.5 | 起步时直接给最终目标速度的概率 |
| `speed_increment_m_s` | 0.5 | 逐档加速的首档速度和每档增量，最后一档截到目标速度 |
| `increment_interval_range_s` | [0.1, 0.4] | 逐档加速的间隔秒数，每回合均匀采样一次 |

时间取整到控制拍。等待期间线速度与偏航速度命令为零，保持目标车高，
不消耗对齐时限，也不累计行进时长、进度或越障奖励。开始行进的回合记录
`terrain_cross/stairs_up/wait_s` 和 `increment_interval_s`，后者为 0 表示直接给速。
旧存档缺少 `approach` 时沿用对齐后立即给目标速度的行为。

| `env_cfg.terrain_cross` 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `align_tolerance_deg` | 8.0 | 相对 +x 的最大偏航误差（度） |
| `align_height_tolerance_m` | 0.03 | 最大高度误差（米） |
| `align_hold_s` | 0.1 | 两项同时达标的连续时间（秒），任一超限重新计时 |
| `align_timeout_s` | 2.0 | 对齐总时限（秒），不含起身时间，不随连续达标计时清零 |
| `align_reward_scales.align_success` | 2.0 | 连续达标当拍奖励一次 |
| `align_reward_scales.align_time` | -1.0 | 每秒对齐耗时扣分，按控制周期积分 |
| `align_reward_scales.align_timeout` | -5.0 | 超过对齐时限仍未达标时扣一次并结束回合 |

对齐专项奖励叠加在 locomotion 上，零速度命令下也生效。恰好在截止拍完成对齐算成功。
默认 0.1 秒完成的专项净奖励为 +1.9，2 秒超时为 -7。对齐超时按任务失败处理，
不触发物理死亡惩罚或 PPO 时间截断自举。若同拍已有物理终止、越界或回合时间截断，优先按原原因结算。
使用旧存档配置续训时，缺失的对齐时限和专项奖励保持关闭。使用 `--resume-config current` 启用当前配置。

ToF 启用时，只有停车回合按前向射线安装位置、出生高度与 yaw 自动计算出生距离：
光心在边缘前、假想平地落点在边缘后，两侧保留 `reset.standing_tof_margin_m`（默认 2 cm）。
默认安装和出生高度下基座距边缘约 0.30–0.35 m，普通越障仍使用 `distance_range_m` 保留助跑距离。
如果安装、量程或 yaw 使该距离区间不存在，会报错；关闭 ToF 时沿用普通出生范围。
停车回合线速度和偏航速度命令为 0，高度命令只采样一次，
整个回合跳过周期命令重采样；到下次物理 reset 才重新决定停车或越障。
停车回合只使用基础奖励，不计入越障尝试、失败或难度课程；回合日志记录 `terrain_cross/<地形>/parking`。
课程可通过 `targets.terrain_cross.terrains.<地形名>.reset/commands` 覆盖这些范围，
均在下次 reset 生效。各地形共享现有 locomotion 基础奖励。
起步调整期间沿用 locomotion 的奖励和门控，保留高度跟踪。越障行进至通关当拍使用地形奖励覆盖和 `tracking_gate`。
从通关的下一控制拍起，行进和静止命令都恢复当前课程的 locomotion 权重与门控，直到该环境 reset。
原有命令保持不变，下台阶尚未结束的落地稳定性窗口仍按原规则结算。
课程可通过 `targets.terrain_cross.terrains.<地形名>.tracking_gate` 局部覆盖，下一控制步生效。
双轮都越过几何终点加 `finish_distance_m`（默认 0.3 m），在所属地块内连续双轮支撑
`success_hold_s`（默认 0.2 s），机身无接触且倾角不超过 `max_tilt_deg`（默认 30°）即完成。
梯形波的几何终点为经过一次下坡、低平台、上坡后的下一个高平台起点。
成功后继续当前物理回合；未完成就终止或 timeout 则计失败。每次越障只结算一次结果。

各地形奖励叠加在当前 locomotion/jump 的奖励上。以下为下台阶的部分默认权重。

```python
configs["env_cfg"]["terrain_cross"]["terrains"]["stairs"]["reward_scales"] = {
    "progress": 2.0,   # 只奖励新增最远进度，整段累计最多 2，往返不能重复刷分。
    "success": 5.0,    # 完成时结算一次。
    "failure": -10.0,  # 已起步但未完成就结束时结算一次。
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

### TensorBoard 越障成功率

在 Scalars 中搜索 `terrain_success/all` 看总体表现，换成 `terrain_success/stairs_up` 等可看单个地形。
默认分阶段训练还可在 Custom Scalars 的「地形跨越」里对比同一张图上的三条曲线。建议将 TensorBoard 平滑设为 0。

| 曲线 | 计算方式 | 用途 |
| --- | --- | --- |
| `overall_pct` | 100 × 成功数 / 已结算数 | 从对齐到通关的总体成功率 |
| `start_pct` | 100 × 已起步数 / 已结算数 | 判断是否卡在起步前 |
| `after_start_pct` | 100 × 成功数 / 已起步数 | 判断起步后能否完成跨越 |

三条曲线使用最近 100 轮 PPO 已结算的同一批尝试。已起步数等于 `completed - alignment_failures`。
先跨训练进程、轮次合计样本数，再算百分比。总体曲线还会合并各地形的样本。
例如 100 次已结算，60 次已起步，54 次通关，对应的三项为 54%、60%、90%。
分母为零时跳过该点。训练开始、续训或场景重建后，未满 100 轮使用已有轮次。统计窗口不参与难度升降级。

原始单轮计数及比例仍在 `terrain_cross/<地形名>/`，按地形合并各难度和训练进程的结果，比例范围为 0 到 1。
`attempts` 从进入起步对齐的第一拍计数，跳过对齐时从实际起步计数。停车和起身期间不计入尝试。
对齐开始后，起步前因超时、越界或物理终止而结束的回合计入 `alignment_failures`，
同时作为一次失败计入 `completed` 和地形难度课程。每次尝试只结算一次，仍在对齐的回合暂不结算。
`success_rate` 和 `failure_rate` 以本轮 `completed` 为分母，回合指标 `success` 也包含对齐失败。
`alignment_timeouts` 单独统计触发对齐时限的次数，属于 `alignment_failures` 的子集。
发生过对齐的回合记录 `align_duration_s`、`align_height_miss_rate` 和 `align_yaw_miss_rate`。
后两项分别为该回合对齐期间高度、偏航超限的控制拍占比，同一拍可同时超限。
`reward_align_success`、`reward_align_time` 和 `reward_align_timeout` 记录各项对齐奖励的回合累计。
对齐失败不额外扣越障失败奖励，行进奖励、最大进度和行进耗时仅统计已起步的回合。
checkpoint 保存各地形奖励权重、当前难度和未满判定窗口的累计样本，加载后物理回合和运行 buffer 按统一 reset 流程重建。

### Reset 恢复

1. env 按当前课程的 reset 范围采样位置、姿态扰动和速度，再按 recovery 概率决定是否使用 JSON 模板。
2. env 将模板与扰动组合、适配当前地形，校正穿地后写入初始物理状态和传感器状态。
3. env 清空 jump，调用 `recovery.reset(env, mask)`。
4. 命中姿态池的环境进入 recovery，覆盖命令为零速度和起身高度；未命中时执行平地命令或进入越障起步调整。
5. 站稳完成的这一步结算 recovery 奖励；平地重新采样命令，越障先调整高度和朝向再前进，不重置物理状态或策略记忆。

恢复期间允许倾倒与机身接触，恢复超时或求解器错误仍终止回合。
recovery 的 `config.py` 中，`NGXY_RESET_POSE_FILES` 指定当前模型在 `reset_pos/ngxy_infantry_v1/` 内的姿态清单。
创建配置时将 JSON 读入 `recovery.reset_pos.pose_pool`，存档后 reset 只采样数值模板，
不再读取文件。每个待 reset 的环境独立进行概率采样，命中后再从池中均匀选取模板。
未命中时使用默认关节位置和所在地形的普通复位配置，采样编号为 `-1`，也不进行快照穿地校正。
只更新本次 reset 环境的采样编号。

`recovery.reset_pos.probability` 默认 `0`，课程通过 `targets.recovery.probability` 调整。
`0` 全部默认复位并直接执行平地或地形命令，`1` 全部从姿态池复位并执行恢复。

平地与越障共用以下恢复复位规则。

| 数据 | 组合规则 |
| --- | --- |
| base 位置 | 沿用出生点 x、y，高度叠加 `JSON z - reference_base_pos[2]` |
| base 朝向 | 保留快照横滚和俯仰并叠加复位扰动，偏航统一为 0° |
| base 速度 | 平地从 `base_init_lin_vel_range` / `base_init_ang_vel_range` 采样，特殊地形为零 |
| 关节位置 | 完整还原 JSON 中的电机、被动关节、轮子和弹簧位置 |

当前模型使用 `reference_base_pos=[0, 0, 0.08]`，范围 `[0.08, 0.08]` 保留 JSON 高度。
位置和姿态扰动后如碰撞体穿地，只向上修正高度，
`clearance_m=None` 可关闭此校正。

课程切换后，下次 reset 自动使用最新概率和范围。概率为 0 或将 `reset_pos` 设为 `None` 时，
普通复位采用 `base_init_*` 和 `default_joint_pos`。旧配置若显式提供 `reset_joint_pos`，仍按该配置覆盖关节位置。

### Jump 命令输入

平地和跳台的默认高度指令由 `tasks/jump/config.py` 的 `get_height_profile()` 生成。
`jump.height_profile` 中的高度指 base 原点到两侧轮底的平均竖直距离。腾空净空的目标值由档位高度加 `jump.clearance_margin_m` 得到。

| 配置项 | 默认值 | 用途 |
| --- | --- | --- |
| `approach_height_m.JUMP_20` | 0.10 m | 小跳助跑和伸腿起点 |
| `approach_height_m.JUMP_40` | 0.08 m | 大跳助跑和伸腿起点 |
| `extended_height_m` | 0.25 m | 两档伸腿终点 |
| `retracted_height_m` | 0.08 m | 两档收腿终点 |
| `retract_duration_s` | 0.10 s | 从伸腿终点到收腿终点的用时 |

1. 平地按重采样周期采样新的 locomotion 命令。进入 `jump` 课程后，符合条件的重采样有 50% 概率安排跳跃，其中 JUMP_20 占 30%，JUMP_40 占 70%。显式指定档位和按地形触发的跳台不参与抽样。
2. `jump.on_resample` 消费请求或按概率选择模式。命中后保持本次采样的 `vx`，将 yaw 角速度置零。JUMP_20 全程以 0.10 m 助跑，JUMP_40 全程以 0.08 m 助跑。助跑期间使用 locomotion 奖励，模式和相位观测为零。
3. 默认在 8 s 窗口的第 6.9 s 直接伸腿，开始 1.1 s 跳跃周期。伸腿开始时才输入模式和相位，模式输入分别持续 0.6/0.8 s。两种模式都用 0.20 s 伸到 0.25 m，再用 0.10 s 收到 0.08 m。

平地的 `jump.request(mask, mode=0)` 只排队，下一次命令重采样时安排在窗口末尾触发。
平地和越障都可调用 `env.jump.trigger(mask, mode=0)` 直接启动所选模式，返回实际接收的环境掩码。
恢复、起步调整或跳跃中的行忽略普通触发。越障不触发周期随机跳跃。
eval 的 J 使用 `restart=True`，可打断恢复或已有跳跃。默认两档均立即伸腿。
reset 不触发 jump，并清除待执行的跳跃；准备、恢复或跳跃执行中不接受新的命令采样覆盖。
常规命令重采样仍按回合内的固定周期触发。jump 结束恰好遇到采样边界时，本拍正常采样下一窗口命令。

jump buffer 保留起跳和落地历史、连续腾空计数、净空峰值及上一步峰值。
`rebound_seen` 记录首次落地后再次双轮离地，供跳台落稳判定使用。
模式与相位观测直接由当前状态生成。
跳跃开始时缓存准备阶段的直行命令，供 jump 结束后使用。

每个控制步只结算实际执行阶段的奖励：recovery、jump 或 locomotion。
组件完成的最后一步仍归该组件，奖励先结算，再发布下一步命令。
全量与局部 reset 均按 mask 清理各自的 buffer 和奖励累计。

### 起身和跳跃奖励

recovery 沿用旧版起身奖励的形状和默认权重，保留新框架已有的六个简称：
`height`、`balance`、`leg_angle`、`success`、`speed`、`failure`。
补回轮底离地距离、翻倒时的轮支撑力、速度跟踪、腿部对称、关节速度、
动作平滑、轮子离地和机身接触奖励。完成起身后的静止跟踪由 locomotion 负责。
当前没有旧版动态释放标记，因此不接入“动态释放至首次落地期间免除离地惩罚”的分支。

平地跳和跳台共用 `tasks/jump/config.py` 中的 `JUMP_REWARD_SCALE = 0.30`。
创建默认配置时，Jump 除物理死亡外的所有权重以及跳台三项专属权重均乘此系数。
存档中保存缩放后的权重，加载时不会再次缩放。默认控制周期 0.01 s 下，Jump 成功一次 +30，
物理死亡 −100。跳台另计通关 +5 或失败 −10。

Jump 共 19 项，以下分值按默认控制周期和缩放系数计算。分档权重和分值均按 JUMP_20、JUMP_40 的顺序排列。

| 阶段 | 奖励与状态 |
| --- | --- |
| 全程跟踪与姿态（4 项） | 前向速度、yaw 角速度、机身平衡、两腿对称 |
| 动作与接触约束（5 项） | 轮和腿的动作变化、离地轮速、腿到限位后继续伸腿、机身或腿部碰撞 |
| 起跳（2 项） | 支撑期向上速度每拍 ±0.15 / ±0.24。首次合格腾空时离地速度一次性奖励最多 +4.5 / +9.0 |
| 腾空（3 项） | 合格腾空上升期收腿每拍最多 +0.45 / +0.90。首次合格腾空只奖励新增净空，累计最多 +10.8 / +18.0。超过目标 3 cm 后只扣新增超高 |
| 落地（2 项） | 首次触地起惩罚机身三轴加速度平方。净空达标且双轮支撑后，按姿态、角速度和竖直速度奖励落稳 |
| 结果（3 项） | 成功一次 +30，失败按净空缺额比例扣 0 至 1.5 分，物理死亡另扣 100 分 |

`takeoff_upward_velocity` 在支撑期按当前向上速度与弹道参考速度的比值计分。参考速度只用于这项过程奖励。

`takeoff_velocity` 记录最后有效支撑时的机身高度 h₀，并在双轮首次无接触且轮底均高于当地地面 2 cm 时采集机身高度 h₁ 和竖直速度 v₁。
按弹道近似折算到支撑末拍的速度平方 `v² = max(0, max(v₁, 0)² + 2g(h₁ − h₀))`。
首次连续腾空满 0.06 s 时，按 `min(v² / takeoff_velocity_cap_m_s², 1)` 结算一次，反弹不重复计分。
两档默认都在 3.0 m/s 给满分。该阈值只控制计分，实际净空与超高仍按机身和双轮位置独立结算。

`flight_leg_retraction` 在首次连续腾空满 0.06 s 且机身竖直速度为正时生效，到达最高点后停止，给伸腿落地留出时间。
左右轮分别按 base 原点到轮底的竖直距离计分，再取平均。距离为 0.08 m 时满分，随偏差线性递减，偏差达到 0.17 m 时为零。

腾空净空以起跳地面为基准，每拍取左右轮底和机身底面三者的最低高度，再记录首次合格腾空的峰值。
机身底面按 base_link 原点下方 `base_bottom_offset_m = 0.04 m` 估算，原点高 0.08 m 时底面高 0.04 m。
默认跨台余量为 0.02 m，20/40 cm 档的平地成功净空为 0.22/0.42 m。
两轮与机身底面须在同一拍达标。按收腿高度 0.08 m 估算，计算起跳速度用的 base 原点目标为 0.30/0.50 m。
净空进度在目标处封顶，超高缓冲由 `clearance_excess_buffer_m = 0.03 m` 设置。
落地后站高和二次腾空不能补成绩。
连续腾空满 0.06 s 后计入这段腾空的峰值。倾角超过 `jump_max_tilt_deg` 或 env 物理终止时，
清零有效峰值，一次性追回已发净空进度和成功奖励。每次跳跃最多结算一次失败扣分。
最终统计按跳跃窗口结束或回合终止时的有效结果计算。

平地跳的结果在 env 判断本拍终止后、reset 前结算。窗口结束后返回 locomotion，成功或失败不额外 reset。

#### 单级跳台

`jump_step_20` 和 `jump_step_40` 分别使用 20 cm 和 40 cm 单级台阶，复用越障的地块、对齐和统计。
当前配置第 6500 轮开启平地跳跃，第 10000 轮两档跳台各获得 5% 的出生采样权重。训练入口默认 15000 轮。
第一次启用平地跳跃或跳台时，runner 在采样前检查 actor 和 critic 的两维模式与四维相位。
对均值、方差和标准差全为零的列，将标准差设为 `1 - eps`，方差设为其平方，保留全局计数。
之后沿用 RSL-RL 的在线统计。checkpoint 的 `infos.jump_normalizers_primed` 记录是否已处理。
行驶与跳跃共用关节动作缩放 0.25 rad 和轮速缩放 30 rad/s。普通行驶时同侧前后电机目标角差限制为 ±1.24 rad。
跳跃期间按 `jump.buffers.active` 逐环境取消目标角差限位，包含模式信号结束后的收腿和落地阶段。跳跃结束即恢复限位。
普通复位从关节零位、离地 0.08 m 开始。两档均在台阶前 3–4 m 出生。对齐和助跑时，20 cm 档使用 0.10 m，40 cm 档使用 0.08 m。

训练和自动评估按 `jump.distance_tables` 对前进速度指令线性插值，以 base 到台阶前沿的水平距离触发。
例如 2 m/s 时，20 cm 档距前沿 0.60 m 时伸腿，40 cm 档距前沿 0.80 m 时伸腿。手动评估保留按键触发。

跳台要求合格腾空、首次落在台面，跳跃窗口结束时双轮均超过前沿 0.30 m，并已连续稳定支撑至少 0.16 s。
助跑超时或落台失败会结束本次训练回合。按地形查看 `terrain_success/<地形>/overall_pct`，
用 `terrain_cross/<地形>/trigger_error_m` 检查实际伸腿距离与表值的差异。

两档跳台在 `tasks/terrain_cross/config.py` 分别配置下列事件奖励，直接按分值结算，不乘控制周期。
TensorBoard 按地形记录每回合的 `terrain_cross/<地形>/reward_<奖励名>`。

| 奖励名 | 默认分值 | 计算方式 |
| --- | ---: | --- |
| `step_edge_clearance` | 0 至 +3 | 左右轮首次向前越过前沿时，按相邻两拍插值估算该轮与机身底面中较低者的净空。高出台面 0 至 2 cm 线性给每轮 0 至 1.5 分，超过 2 cm 封顶。 |
| `step_landing_depth` | 0 至 +3 | 合格起跳后首次触地须有轮子在台面承重。按较靠后的轮心越过前沿的水平距离线性计分，30 cm 封顶，落地后继续前进不补分。 |
| `step_wall_collision` | −3 | 轮子或腿部首次撞击前沿立面时扣一次，包含失败当拍。只统计距立面 1 cm 内、单位法向的 x 分量绝对值至少 0.5 且法向力超过轮接触阈值的接触点。 |

两档的过沿净空奖励共用 `jump.clearance_margin_m`，落点奖励按 `terrain_cross.step_landing_depth_m` 封顶。这些奖励独立于落稳通关判定。

共享物理奖励可以复用 env 的计算函数；每个组件仍拥有独立的权重、输出和回合累计。
jump 权重支持标量或按 `JUMP_20/JUMP_40` 排列的列表。
前向速度跟踪使用 `lin_vel_sigma`。落地稳定使用 `tilt_sigma` 和 `vertical_vel_sigma`，
yaw 跟踪与落地 roll/pitch 角速度共用 `ang_vel_sigma`。sigma 是指数分母，单位与对应误差平方一致。
recovery 的成功、速度和失败事件不乘 `dt`。Jump 只有 `death` 不乘 `dt`，其余项均乘 `dt`。

除起步调整外，特殊地形的静止命令统一使用 locomotion 奖励与跟踪门控，不使用各地形的行进权重，
也不结算越障附加奖励（包括独立的落地稳定窗口）。公共静止权重位于
`tasks/terrain_cross/config.py` 的 `TERRAIN_REWARD_OVERRIDES["standing"]`，默认留空：
未列出的项实时继承 locomotion 当前课程权重；填入同名项即可对所有特殊地形统一覆盖，
例如 `"base_balance": -20.0`，权重 `0.0` 表示关闭。平地、起步调整和通关后的控制拍不受该配置影响。
课程可通过 `terrain_cross.standing_reward_scales` 更新覆盖，覆盖值随组件状态保存和恢复。

stairs_up 的 `stairs_up_wheel_support` 只奖励双轮在升高台面承重时取得的新增最远进度。
两轮各自向上的法向支撑力都须超过接触阈值，允许分别位于不同级台阶。
入口前地面、仅单轮上台、撞立面或墙面摩擦不计；机身接触、失败和静止命令不计。
与 `progress` 共用归一化进度纪录，每拍奖励为 `1.0 × progress_delta`，不乘 `dt`。
停留、退回再走到原位置、到达终点后的稳定等待均不加分。默认每回合最多 +1，权重位于
`TERRAIN_REWARD_OVERRIDES["stairs_up"]`，台面高度容差复用 `wheel_wall_force.surface_tolerance_m`。

stairs_up 的 `stairs_up_wheel_airborne` 在非静止命令、有效越障且机身无接触时生效：
先有轮子支撑，再首次双轮失去地面支撑时奖励一次，每回合最多一次，reset 后重新计奖。
任一轮仍有地面支撑时不触发；撞台阶立面和墙面摩擦不算地面支撑，出生腾空不计奖。
该项不乘 `dt`，默认权重为 `1.0`，位于 `tasks/terrain_cross/config.py`。

普通上台阶另有三项首级台沿奖励，均按事件计分，不乘 `dt`。只有在通道内有效行进时才计分，
双轮都首次过沿后停止，后退再上台不能重复领取。目标值位于 `terrains.stairs_up.traversal`。

| 奖励 | 计分方式 | 单回合上限 |
| --- | --- | --- |
| `stairs_up_leg_retraction` | 基座首次越过入口且高于台面时分别记录左右腿长。取同一拍两侧缩短量的较小值，只给正向新纪录的增量，每米 +10 | 一级台阶高度（米）× 10，20 cm 时 +2 |
| `stairs_up_leg_backswing` | 基座在台面上方时，取同一拍两腿实际后摆角的较小值，按 `backswing_target_deg`（20°）归一化，只奖励正向新纪录的增量 | +1 |
| `stairs_up_edge_clearance` | 每个轮心首次向前越过入口时，在相邻控制拍间插值计算轮底到台面的净空。允许错拍，第二轮过沿且两轮均在沿后时，取较小净空按 `clearance_target_m`（2 cm）归一化，任一侧非正则为 0 | +2 |

例如左腿缩短 12 cm、右腿缩短 3 cm，双腿缩腿纪录为 3 cm。即使下一拍左右互换也不会再加分。
用 `--resume-config saved` 加载缺少 `traversal` 的旧配置时，仍按平均腿长计分，后摆和净空奖励关闭。

`stairs_up_wheel_wall_force` 在双轮都无地面支撑时，惩罚两轮对各级台阶竖直面的
法向力之和（N），默认权重 `-0.02`，按 `dt` 积分。支撑由非立面接触的向上法向力判定，
任一轮有地面支撑即关闭该项；撞墙接触和墙面摩擦不视为地面支撑。
立面筛选由 stairs_up 的 `wheel_wall_force.normal_x_min/surface_tolerance_m` 配置。

`platform_ridge_up` 同样启用双轮台面支撑、首次双轮离地、入台后缩腿和腾空撞立面四项奖励，
名称依次为 `platform_ridge_up_wheel_support/wheel_airborne/leg_retraction/wheel_wall_force`。
各项权重可在 `TERRAIN_REWARD_OVERRIDES["platform_ridge_up"]` 独立调整。
支撑按新增最远进度计分，默认每回合最多 +0.5。四项中只有撞立面按 `dt` 积分。
入口低平台已移除，其原位置为平地；窄凸台和后方平台的位置、高度保持不变。
支撑覆盖窄凸台和后方平台的真实顶面，允许双轮位于不同台面；
撞立面只计算各段实际外露的高度范围，任一轮有地面支撑时关闭。
缩腿仍按平均腿长计分，在 baselink 首次越过凸台入口且位于台面上方时固定基准，每回合累计上限为凸台高度。
事件防重复、部分 reset、静止命令和越障结束的计分规则与 stairs_up 相同；接触容差使用本地形的
`wheel_wall_force.normal_x_min/surface_tolerance_m`。

### 下行平台凸台的三段奖励

`platform_ridge_down` 沿 +x 从 30–34 cm 高的出发平台翻过 35 cm 高、15 cm 宽的窄脊，
经过 20 cm 高、80 cm 长的中间平台，最后下到地面。计分使用各地块的实际几何。
在 `tasks/terrain_cross/config.py` 的 `TERRAIN_REWARD_OVERRIDES["platform_ridge_down"]` 调整各项上限。

| 奖励项 | 每回合上限 | 计分条件 |
| --- | ---: | --- |
| `platform_ridge_down_crest` | +0.50 | 双轮翻脊进度刷新纪录 |
| `platform_ridge_down_platform_landing` | +0.50 | 中间平台首次着地后双轮稳定承重前进 |
| `platform_ridge_down_ground_landing` | +0.75 | 最后一级下到地面后双轮稳定承重前进 |

翻脊时，先将每个轮子的前进距离和轮底抬升高度分别归一化到 [0, 1]。
前进区间从轮心距入口一个轮半径处到窄脊出口，抬升区间从出发平台顶面到脊顶。
两者相乘后取左右轮较小值，仅奖励超过历史最高值的增量。两轮都须在出口前或出口后一个轮半径内。

两处落地各有独立的 0.12 s 窗口。任一轮的轮底在目标表面高度 ±2 cm 内、轮心位于该段，
且向上的法向支撑力超过轮接触阈值时开启。双轮同时满足条件才给分。
得分随竖直速度、横滚和俯仰角速度、机身倾角增大而衰减，并乘以前进速度与指令速度之比（限于 0–1）。
每拍按窗口总拍数均分上限，弹起或停车不会重开窗口。跳过中间平台仍可获得最终落地奖励。

三项均不额外乘 `dt`，只在越障活动期间结算。静止命令、机身接触、越界和终止时不给分。
TensorBoard 在 `terrain_cross/platform_ridge_down/reward_<奖励项>` 记录各项回合累计值。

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
tile 的 `difficulty` 为初始等级。当前训练配置将每种地形的 `review_probability=0.4` 份额均分给低于目标的等级，
其余份额给目标等级。例如上台阶目标为 20 cm 时，12、16、20 cm 的采样比例分别为 20%、20%、60%。
最低等级或单等级仍占该类型的全部份额。零权重类型不采样，增加等级数不改变类型比例。
旧存档未设置该字段时按 0 处理。使用 `--resume-config current` 续训可采用当前复习比例。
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
`terrain_curriculum/<地形>/level_<等级>/` 下的 `completed`、`successes` 和 `success_pct` 分别记录每轮完成数、成功数和有样本时的成功率（%）。复习级结果不参与目标级升降判定。
设置 `curriculum.enabled=False` 可只创建指定 `difficulty` 的固定地形；自动课程每种类型配置一项即可。
需要覆盖某一块的几何参数时，在该 tile 中添加 `parameters` 字典，其优先于 `difficulty`。
难度表随配置存档；当前配置要求显式 `preset`，不再迁移 `flat` 或忽略旧字段。

总课程通过 `targets.terrain_weights` 控制类型占比，`tiles[].weight` 作为未启用总课程时的默认权重。
默认日程如下，数值为每次 reset 的目标采样概率；类型集合变化时会统一重置回合：

| PPO 轮数 | plane | stairs | stairs_up | slope_up | slope_down | square_wave | platform_ridge_down | platform_ridge_up |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0～9999 | 100% | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 10000 起 | 60% | 5% | 10% | 10% | 5% | 0 | 10% | 0 |

`config.py` 的 `USE_TOF` 默认关闭。开启后从建场起预留观测通道，越障阶段开始输入测距。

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
`1/2` 选择 `JUMP_20/JUMP_40`（默认 20 cm），手动控制时同步设置对应的助跑高度。`J` 启动所选模式。
跳跃期间保留起跳时的前向速度，结束后恢复键盘命令；恢复或跳跃期间重复按 `J` 不排队。
`K` 从 checkpoint 保存的姿态池随机复位并执行 recovery，`Backspace` 跳过姿态池使用普通复位，
两者均清空策略记忆，且不会修改后续自动复位的课程概率。未配置姿态池时 `K` 输出提示。
完成起身后回到当前地形的命令。`Enter` 重新聚焦机器人。

在仿真窗口按 `R` 开始录制当前视角，再按一次 `R` 停止并选择 MP4 保存位置，无需启动参数。
请在关闭窗口或达到步数上限前按第二次 `R`，否则 Genesis 会丢弃未保存的录像。

需要全程自动录像时，追加 `--record`，用独立的 1280×720 跟随相机录制 MP4。鼠标调整窗口视角不影响这份录像。
默认保存到 `records/eval_<时间戳>.mp4`，也可以指定文件路径。关闭窗口或达到步数上限时完成写入。
`--record-fps` 默认为 30，按仿真时间采样，不能超过策略控制频率。

```bash
# 手动控制并录像
python -m src.genesis.eval -e wheel_leg_infantry --record
# 无窗口自动评估，默认控制周期下 1000 步对应 10 秒
python -m src.genesis.eval -e wheel_leg_infantry --no-vis --steps 1000 --record records/demo.mp4 --record-fps 60
```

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
