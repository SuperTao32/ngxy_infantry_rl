# MuJoCo Sim2Sim 与 Actor Probe

在项目根目录运行。工具从 Genesis checkpoint 同目录的 `cfgs.pkl` 读取底盘 MJCF、策略网络、传感器和控制参数。MuJoCo 默认在平地上以 1 ms 子步运行，策略周期沿用训练配置。命令使用普通行驶模式，ToF 输入按 checkpoint 对应的课程阶段开启。

脚本回放跳跃时，在每个跳跃控制步向 `step` 和预览用的 `motor_targets` 传入 `jump_active=True`，包括模式信号清零后的落地阶段。该参数只取消本步的关节目标角差限位，不生成跳跃命令。默认按普通行驶限位。

## 交互回放

```bash
.venv/bin/python -m src.mujoco \
  --checkpoint-path logs/your_experiment/version_0000/model_1000.pt \
  --output /tmp/mujoco_actor_probe.csv
```

也可用 `-e 实验名 --version 版本号 --checkpoint 轮次` 选择模型。省略版本和轮次时自动选择最新可用 checkpoint。

- 窗口启动时暂停。用 **Run** 连续执行，**Step** 执行一个策略周期。用 **Commands** 调整前进速度、偏航角速度和目标高度。
- 在 **Input** 或 **Output** 页调整车身世界系 RPY、离地高度及左右虚拟腿长和摆角，或从模板重置。摆放后速度、动作历史和循环网络记忆归零。
- **Input** 显示当前物理量和实际送入 actor 的观测。**Output** 显示原始动作、换算后的目标和实际下发的目标。**Plots** 显示最近 5 秒的电机目标、反馈、速度、力矩和 IMU 读数。
- **Simulation** 可独立切换动作延迟、观测延迟、电机力矩响应和力矩输出，也能调整腿电机零点及 IMU 安装偏差。启动时延迟与电机响应沿用 checkpoint 配置。
- **Copy frame CSV** 复制当前帧，`--output` 持续记录。CSV 字段顺序与 [Genesis Actor Probe](../../tools/actor_probe/README.md) 一致，可按索引对照。

### 视角控制

在左侧画面按住鼠标左键拖动旋转视角，右键拖动平移，滚轮向上拉近、向下拉远。

默认开启 **Follow robot**，相机会随底盘移动和升降，并保留手动调整的角度、距离和平移偏移。
按 `F` 或点击左上角的复选框切换跟随和自由视角。按 `Enter` 或点击 **Recenter** 可重新对准机器人并开启跟随，保留当前角度和距离。

### 键盘控制

聚焦 MuJoCo 窗口后按 `P` 开始运行。每次按键调整一次，松开后保持当前命令。暂停时可以先调好命令，再按 `N` 单步查看结果。

| 按键 | 操作 |
| --- | --- |
| `↑` / `↓` 或 `W` / `S` | 前进速度增加 / 减少 0.5 m/s |
| `←` / `→` 或 `A` / `D` | 偏航角速度增加 / 减少 0.5 rad/s，正值左转 |
| `PgUp` / `PgDn` | 目标高度升高 / 降低 0.05 m |
| 空格 | 前进速度和偏航角速度清零，保留目标高度，仿真继续按原状态运行 |
| `P` / `N` | 切换运行与暂停 / 暂停时单步 |
| `Backspace` | 按面板选中的姿态复位，恢复默认命令并暂停 |

键盘从 `--command` 或 **Commands** 面板的当前值开始调整。每个轴默认取 checkpoint 基础配置和所有课程阶段 `command_ranges` 中的最低下限与最高上限，速度范围也包含零。例如，基础速度为 `[3, 3]` 而课程中有 `[-3.2, 3.2]` 时，键盘可在 −3.2 到 3.2 m/s 之间调节。编辑面板数值时快捷键暂时失效。

## 普通行驶上台阶

`--scene stairs_up` 加载 20 cm 高的单级台阶，前沿位于世界 x=0，初始车身中心距前沿 1 m。以下示例先给高度命令，运行后可用方向键起步。

```bash
.venv/bin/python -m src.mujoco -e ng_v6 --version 1 --checkpoint 7000 \
  --scene stairs_up --command 0 0 0.26
```

[批量复测工具](../../tools/stairs_up_probe.py) 在每次试验前清空策略记忆、动作和观测历史，按存档的高度容差和保持时间原地升高。之后等待 `--wait` 秒再起步，不主动转向。默认直接下发速度指令，`--key-interval` 大于零时从 0.5 m/s 起按指定秒数逐档增加 0.5 m/s，直到达到目标。等待和按键间隔按控制周期取整。

```bash
.venv/bin/python -m tools.stairs_up_probe \
  --checkpoint-path logs/ng_v6/version_0001/model_7000.pt \
  --distance 0.7 1.2 --speed 1.5 2.0 --height 0.25 0.26 \
  --yaw 0 --wait 0.6 --key-interval 0 0.2 --seed 42 \
  --output /tmp/stairs_up_7000.csv
```

每个参数组合一行，输出到新文件。省略 `--height` 时取该存档 `stairs_up` 的最高目标车高。每次从起步起最多等 4 s 触台，触台后最多观察 2 s。

- `reached` 表示至少一拍双轮越过终点并接触台面、基座和腿部无触台且倾角合格。`stable` 还要求连续满足存档的保持时间。终点距离、倾角和受力阈值均来自存档。两者的分母都包含未起步和未触台的试验。
- `first_contact` 记录首次检测到的受力连杆。`approach_vx_m_s`、`approach_height_m` 取其前一控制拍。动作与传感器延迟沿用 MuJoCo 回放设置。
- 每侧的 `retract_120ms_m` 和 `retract_m` 分别是触台前一拍腿长减去触台后 120 ms、350 ms 内最短腿长。`swing_deg` 和 `target_swing_deg` 是后 350 ms 内的最大实际和下发摆角，正值表示向后。
- `target_gap_drop_rad` 使用下发的前电机角减后电机角，记录这个差值在 350 ms 内的最大下降量。另列出下降 0.2 rad 和实际缩腿 2 cm 相对触台的首次达标时间（ms）。未达标记为 NaN。这两个阈值仅用于比较响应时间。

## RMUC2027 场地

用 `--scene rmuc2027` 加载完整场地，底盘从红方 B 洞中心前方 0.8 m 处沿 +X 方向出发。场地保留两侧的坡道、台阶、围挡、发射舱和六个通道。ToF 测距使用场地碰撞面。

中央高地东西两侧入口默认使用 `--highland-collision box`。助跑区末段、20 cm 高的首级台面、35 cm 高的凸沿和 30 cm 高的落地区分别用 Box 碰撞体。正面首级进深 80 cm，凸沿宽 15 cm。首级两端的斜切部分用凸棱柱贴合外观。加载时移除对应的高度场碰撞分块，原始外观和其他区域保持不变。

在同一条命令后追加 `--highland-collision hfield` 可切回原始高度场做对照。两种模式下，车轮接触和 ToF 都使用选定的碰撞面。

```bash
.venv/bin/python -m src.mujoco -e rand_ng_v5 --version 2 --checkpoint 9500 \
  --scene rmuc2027 --command 0.4 0 0.08
```

六个通道的原始最小净高均为 0.25 m。当前无云台步兵在站姿下会碰到红方 B 洞顶板。调试穿洞时，使用 `--tunnel-height` 单独抬高红方 B 洞的顶板外观和碰撞体。以下命令在 0.35 m 净高下回放 4 秒。

```bash
.venv/bin/python -m src.mujoco -e rand_ng_v5 --version 2 --checkpoint 9500 \
  --scene rmuc2027 --tunnel-height 0.35 --command 0.4 0 0.08 --no-vis --steps 400
```

以上示例使用本地训练记录。也可用 `--checkpoint-path` 指定自己的策略。单独查看场地时，运行 `.venv/bin/python -m src.mujoco.rmuc2027`。在 MuJoCo 查看器的 Rendering 面板中启用第 4 组可查看地形和洞顶碰撞体。

场地来自 [Serial_Leg_Simulation 的 RMUC2027 分块场景](https://github.com/ckq1115/Serial_Leg_Simulation/tree/e2e5aea7517102994f1e9470cdc567da044c4059/RMUC2027)。项目将 4,359 个高度场分块打包到 `assets/terrain/rmuc2027/heightfield_tiles.zip`，加载时直接读入内存。红方 B 洞顶板从原外观网格中单独拆出，便于调节净高。官方模型及衍生资源的权利归原权利人所有。

## 无窗口回放

```bash
.venv/bin/python -m src.mujoco \
  --checkpoint-path logs/your_experiment/version_0000/model_1000.pt \
  --no-vis --steps 1000 --command 0.25 0 0.18 \
  --output /tmp/mujoco_rollout.csv
```

省略 `--steps` 时仅执行一次静态推理。可同时指定 `--reset-pose pose_leg_bf`、`--rpy 0 -8 0`、`--height 0.30`、`--left-leg -10 0.22` 和 `--right-leg 10 0.26`。腿参数顺序为摆角（度）和长度（m）。`--help` 列出延迟、电机和 IMU 的覆盖参数。
