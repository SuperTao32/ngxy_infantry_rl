# 系统辨识

在对应部件的 `datasets.train` 填拟合日志，在 `datasets.validation` 填独立验证日志。相对路径从项目根目录填写。

| 部件 | 配置文件 | 默认结果目录 |
| --- | --- | --- |
| 单腿 | [legs/config.yaml](legs/config.yaml)，用 `target` 选 `left_leg` 或 `right_leg` | `tools/sysid/results/pace_<target>/` |
| 双轮 | [wheels/config.yaml](wheels/config.yaml) | `tools/sysid/results/pace_wheels/` |
| 单电机 | [single_motor/config.yaml](single_motor/config.yaml) | `tools/sysid/results/single_motor/` |

在项目根目录选一条命令运行。每条命令只读取对应部件的配置。可通过配置中的 `output` 修改结果目录。

```bash
# 单腿
uv run --locked python -m tools.sysid.legs.sysid_leg
# 双轮
uv run --locked python -m tools.sysid.wheels.sysid_wheels
# 单电机
uv run --locked python -m tools.sysid.single_motor.motor_sysid
```

## 实测 CSV

单腿和双轮直接读实车记录的扫频与反馈。两列数组展开成七列，时间用 MCU 毫秒数：

```csv
time_ms,ref_0,ref_1,q_0,q_1,dq_0,dq_1
1000,0.50,-0.60,0.50,-0.60,0.0,0.0
1002,0.51,-0.61,0.50,-0.60,0.0,0.0
```

也可用 `ref[0]`、`ref[1]` 这样的列名，或将每个数组写成带引号的 CSV 字段，例如 `1000,"[0.50,-0.60]","[0.50,-0.60]","[0.0,0.0]"`，表头为 `time_ms,ref[2],q[2],dq[2]`。旧串口日志的命名列和秒制 `time` 也可以直接读取。实测 CSV 至少需要 10 行，时间戳严格递增，录制从悬空静止开始。[串口记录格式](SERIAL_README.md)

## 单腿和双轮

| 部件 | 数组顺序 | 参考与控制 | loss |
| --- | --- | --- | --- |
| 单腿 | 前、后主动关节 | `ref` 是 rad。实车与仿真使用相同的位置 PD 和力矩限幅 | 关节角误差平方和沿时间平均 |
| 双轮 | 左、右轮 | `ref` 是 rad/s。实车与仿真使用相同的轮速反馈和力矩限幅 | 轮速误差平方和沿时间平均 |

两者的 `q` 都用 rad，`dq` 都用 rad/s，方向与 MJCF 一致。配置里的 `control_dt` 填实车控制周期，`log_dt` 填 CSV 采样周期，单位都是秒。两者相同可省略 `log_dt`。低频记录要如实填写 `log_dt`，仿真在两帧之间保持上一帧参考。仿真从每条日志的首帧构造初态，用自己的关节状态闭环推进。

默认使用 CMA-ES 拟合附加惯量、黏性阻尼、库仑摩擦和整数拍延迟。每份日志先分别取均值，多份拟合日志等权。验证日志只用于评分。 `parameters` 中单值固定、区间参与优化，省略的机械参数取 MJCF 值。可用 `armature_front`、`armature_left` 等带侧别的键覆盖两个通道共享的范围。单腿也可以用 `encoder_bias_front`、`encoder_bias_rear` 拟合角度零偏。

- 默认用对应部件的悬空 MJCF。实车拆掉气弹簧时，在单腿配置里填 `model` 指向对应的 `*_leg_no_gas_spring.xml`。
- 单腿和双轮配置均启用了输出轴侧的力矩–转速包络与一阶力矩响应。`control` 中的堵转力矩、空载转速、力矩比例及时间常数取自当前 Genesis 电机配置，拟合时固定。双轮的绝对力矩限幅采用双轮辨识配置的 5.2 N·m。
- 默认在目标进入控制器前加延迟。若需要复现 PACE 论文实验的施力延迟，在配置中设 `delay_mode: effort`。[PACE 论文 §2](https://arxiv.org/html/2509.06342#S2) · [PACE 官方控制说明](https://pace.filipbjelonic.com/tutorials/basics/#creating-the-pace-dc-motors)
- 已有辨识结果时，可在该部件配置里填 `replay_params` 指向 `identified_params.yaml`，清空 `datasets.train`，在 `datasets.validation` 填要回放的 CSV。入口会使用保存的控制与参数生成回放曲线和 RMSE。
- 拟合完成时终端的 `[result]` 会打印最终采用的参数和拟合前后的训练 loss，`[params]` 会显示结果文件路径。`identified_model.xml` 保存机械参数，`identified_params.yaml` 保存用于完整回放的控制设定、零偏、延迟和评分。PACE 拟合的闭环延迟与单电机标定的力矩延迟量测口径不同，接入 Genesis 时需按实际控制链路使用。

## 单电机

单电机沿用台架日志 `timestamp,tau_ref,q_fdb,dq_fdb,tau_fdb`，`timestamp` 为微秒。配置中每个 `datasets.train` 或 `datasets.validation` 条目填写 `file` 和输出轴侧 `load_inertia`（kg·m²）。已有旧日志也可通过条目的 `timestamp_unit` 指定时间单位。重复时间戳保留最后一帧，MCU 重启后的日志应分段。[单电机串口格式](SERIAL_README.md)

`fit.mode` 默认是 `torque_response`，拟合力矩比例、一阶时间常数和等效延迟。可在 `fit.torque_response` 设置 `fit_until_s`，用每条训练日志的前段拟合，后段验证。`dynamics` 和 `ideal` 使用 `fit.dynamics`、`loss` 做机械参数辨识，`ideal` 把力矩响应视为瞬时。动力学模式可通过 `optimizer.device` 选择 CPU 或 CUDA。

## 历史 NPZ 和气弹簧辨识

旧的最小二乘程序仍可读取旧串口 CSV。若要延续旧 NPZ 流程或单独拟合气弹簧，可使用下面的兼容入口。气弹簧模式默认拟合预载、线性刚度、二次刚度和阻尼。可以给 `--fit-gas-spring` 指定参数子集，显式列出 `stroke_at_zero_position` 时也会拟合零位压缩量。

```bash
uv run --locked python -m tools.sysid.legs.sysid_leg --leg left \
  --data logs/sysid/left_trial.csv --fit-gas-spring
uv run --locked python -m tools.sysid.wheels.sysid_wheels --data logs/sysid/wheels_trial.csv
```

要对照旧 NPZ 与实测轨迹，见 [图形回放](SERIAL_README.md#回放闭环日志)。
