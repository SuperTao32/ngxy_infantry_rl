# MuJoCo Sim2Sim 与 Actor Probe

在项目根目录运行。工具从 Genesis checkpoint 同目录的 `cfgs.pkl` 读取底盘 MJCF、策略网络、传感器和控制参数。MuJoCo 在平地上以 1 ms 子步运行，策略周期沿用训练配置。命令使用普通行驶模式，ToF 输入按 checkpoint 对应的课程阶段开启。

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

## 无窗口回放

```bash
.venv/bin/python -m src.mujoco \
  --checkpoint-path logs/your_experiment/version_0000/model_1000.pt \
  --no-vis --steps 1000 --command 0.25 0 0.18 \
  --output /tmp/mujoco_rollout.csv
```

省略 `--steps` 时仅执行一次静态推理。可同时指定 `--reset-pose pose_leg_bf`、`--rpy 0 -8 0`、`--height 0.30`、`--left-leg -10 0.22` 和 `--right-leg 10 0.26`。腿参数顺序为摆角（度）和长度（m）。`--help` 列出延迟、电机和 IMU 的覆盖参数。
