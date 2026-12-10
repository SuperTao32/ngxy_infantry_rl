# 单腿闭链系统辨识

`sysid_leg.py` 用同一套 MuJoCo 流程辨识左腿或右腿的前后主动关节。每次拟合四个参数。

| 参数 | 含义 |
| --- | --- |
| `damping_front`、`damping_rear` | 前后主动关节的黏性阻尼，N·m·s/rad |
| `friction_front`、`friction_rear` | 前后主动关节的库仑摩擦，N·m |

## 运行

用 `--leg` 选择辨识侧，联合拟合时可传入多份 CSV。

```bash
.venv/bin/python tools/sysid/legs/sysid_leg.py --leg left --data logs/sysid/left_trial.csv
.venv/bin/python tools/sysid/legs/sysid_leg.py --leg right --data logs/sysid/right_trial1.csv logs/sysid/right_trial2.csv
```

省略 `--leg` 时默认辨识左腿。默认加载 `assets/robot/wheelbipeV14_2/mjcf/<leg>_leg.xml`。更换模型时用 `--model` 指定对应侧的单腿 MJCF。

每条轨迹用 CSV 首帧的 `q_front`、`q_rear` 固定主动关节角度，再根据 MJCF 的闭链约束和限位求解从动关节。轮轴角度沿用 MJCF 默认值，所有初始速度为零。MuJoCo 以 CSV 的参考角度为目标，每步用仿真的关节角度和速度计算 `τ = Kp × (ref_q − q_sim) − Kd × dq_sim`，沿用 MJCF 的力矩限幅。CSV 的实测角度和速度作为拟合观测。

`joint_kp` 和 `joint_kd` 默认分别为 50 N·m/rad 和 2 N·m·s/rad。采集时使用其他增益时，在脚本配置中填写实际值。闭链约束、被动关节参数和轮轴动力学均采用源 MJCF 的设置。模型装有气弹簧时，使用[标称气弹簧模型](../../../assets/robot/gas_spring.py)。

## 采集数据

使用[同目录的 CSV 模板](sysid_log_template.csv)。从实车悬空、关节静止时开始采集，参考角度和实测角度均使用 MJCF 的关节坐标。

```text
time,ref_q_front,ref_q_rear,q_front,q_rear,dq_front,dq_rear
```

| CSV 列 | 含义 |
| --- | --- |
| `time` | 严格递增的时间，s |
| `ref_q_front`、`ref_q_rear` | 前后主动关节 PD 参考角度，rad |
| `q_front`、`q_rear` | 前后主动关节角度，rad |
| `dq_front`、`dq_rear` | 可选的前后主动关节角速度，rad/s。缺失时由角度求导 |

默认采样频率为 500 Hz。其他采样频率可通过 `--sample-rate-hz` 指定，例如 `--sample-rate-hz 1000`。参考角度保留原值。实测速度默认使用 50 Hz 零相位低通滤波，缺少速度时先对实测角度滤波再求导。

开启滤波需要至少 16 个样本。脚本从首帧起按采样序号对齐时间戳，容差取 1 ms 与半个采样周期中的较小值。超限时会提示检查丢帧或采样率。脚本内的 `CONFIGS` 可配置 CSV 路径、PD 增益和滤波参数。设 `filter_cutoff_hz=None` 时使用原始相对时间戳。

## 输出

每侧默认写入 `tools/sysid/results/<leg>_leg/`，可通过 `--out` 指定其他目录。输出包含 `identified_params.npz`、`<leg>_leg_closed_chain.xml`、拟合报告和各条轨迹的 `fit_curves_*.png`。在 Python 中重新加载含气弹簧的导出 XML 后，调用 `tools.sysid.gas_spring.enable_gas_springs(model)` 启用气弹簧。

串口实时验证接收实测力矩，并用串口段首帧的角度求解闭链初态。`--target` 使用 `left_leg` 或 `right_leg`。若辨识时更换了模型或输出目录，给实时验证传入配套的 `--model` 或 `--params`。
