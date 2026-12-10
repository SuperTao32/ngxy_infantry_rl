# 悬空双轮阻尼、摩擦与轴向惯量辨识

实验条件：车身和腿部机械固定，轮子离地，只有左右轮可以转动。
输入参考轮速，用左右轮的实测角速度联合辨识六个参数。

| 参数 | 含义 | 单位 |
| --- | --- | --- |
| `damping_left` | 左轮黏性阻尼 | N·m·s/rad |
| `damping_right` | 右轮黏性阻尼 | N·m·s/rad |
| `friction_left` | 左轮库仑摩擦 | N·m |
| `friction_right` | 右轮库仑摩擦 | N·m |
| `armature_left` | 左轮关节附加转动惯量 | kg·m² |
| `armature_right` | 右轮关节附加转动惯量 | kg·m² |

轮子采用速度反馈，MuJoCo 每步计算 `τ = Kd × (ref_dq − dq_sim)`，
沿用原 XML 的 ±5 N·m 限幅。`wheel_kd` 默认为 0.3 N·m·s/rad，
应设为采集时实机使用的速度反馈增益。

## 模型和初态

脚本直接加载双轮专用模型 `assets/robot/wheelbipeV14_2/mjcf/wheels.xml`。
模型仅包含两个固定支架、两个轮轴转动关节及其电机执行器，没有车身、腿部、
气弹簧或闭链约束，也不与地面接触。这对应机械夹具固定轮轴的悬空实验。

轮子质量、完整惯量张量、质心和重力沿用整车模型。固定轮轴下，每侧的等效轴向
惯量等于轮体绕轮轴的惯量加上该关节的 `armature`。拟合通过调整非负的 `armature`
来估计这项总惯量，下界是模型中轮体本身的轴向惯量。
支架的 `pos`、`quat` 已按此前悬空静置结果写入 XML，
加载时不再依赖整车模型或静置 NPZ 文件。原 XML 文件不会被脚本修改；
输出报告中的模型保存了固定姿态和速度反馈增益。

每条轨迹的轮角度取 CSV 首帧，初始速度设为 0。请从轮子静止时开始记录，
然后施加激励；不应直接使用已经转动中的片段作为轨迹开头。
如果实际夹具姿态不同，可修改 XML 中 `left_wheel_mount`、`right_wheel_mount`
的 `pos` 和 `quat`。保留轮角的模型坐标定义，避免改变编码器零位对应关系。

## CSV 数据格式

同目录的 `sysid_log_template.csv` 提供表头：

```text
time,ref_dq_left,ref_dq_right,q_left,q_right,dq_left,dq_right
```

- `time`：时间 [s]，严格递增，每段至少 10 个样本。
- `ref_dq_left`、`ref_dq_right`：左右轮参考角速度 [rad/s]。
- `q_left`、`q_right`：轮角度 [rad]，零位和正方向与 MJCF 一致。
  有对应角速度列时，仅首帧需填写，后续角度可留空。
- `dq_left`、`dq_right`：可选角速度 [rad/s]；缺失时对相应角度差分估算。

用角度估算速度时，对应角度列须记录整段连续累计角度，先解包每圈跳变的编码器读数。
若原始速度为 rpm，先乘 `2*pi/60` 转成 rad/s。参考速度、实测角度和速度均使用模型的关节方向。参与计算的值必须有限。

建议从静止开始做正转、反转和多个速度档的激励，采集期间保持速度闭环。
加减速提供惯量信息，低速和多速度档数据帮助辨识摩擦与阻尼。
多个 CSV 会联合拟合。
左右轮都需要有足够的运动数据；结果不包含轮地摩擦。

## 运行

依赖与腿部脚本相同：MuJoCo SysID、NumPy、SciPy。
编辑 `sysid_wheels.py` 顶部配置：

```python
CFG = SysIDConfig(
    model=PROJECT_ROOT / "assets/robot/wheelbipeV14_2/mjcf/wheels.xml",
    data=(
        PROJECT_ROOT / "logs/sysid/wheels_forward.csv",
        PROJECT_ROOT / "logs/sysid/wheels_reverse.csv",
    ),
    out=PROJECT_ROOT / "tools/sysid/results/wheels",
    wheel_kd=0.3,
    sample_rate_hz=500.0,
    timestamp_grid_tolerance_s=0.001,
)
```

```bash
python tools/sysid/wheels/sysid_wheels.py
```

结果保存到 `tools/sysid/results/wheels/`，包括辨识报告、包含六个参数的
`identified_params.npz` 和写入辨识参数的 `identified_wheels.xml`。终端同时打印左右轮的
等效轴向惯量。实时验证加载旧版四参数 NPZ 时，附加惯量取自所用的 MJCF。

`armature_left0` 和 `armature_right0` 默认均为 0.001 kg·m²，`armature_max` 默认
为 0.1 kg·m²。`damping_max` 和 `friction_max` 分别默认为 0.5 N·m·s/rad 和 1.0 N·m。

## 离线滤波

当前 `CFG` 按 500 Hz 采样率和 50 Hz 截止频率对实测速度列
进行四阶 Butterworth 双向零相位低通滤波（SciPy `sosfiltfilt`）。参考速度保留原值。
缺少速度列时，先平滑角度再用 `numpy.gradient` 求速度。初始化使用未经滤波的首帧角度。
原始 CSV 不会被修改。上述参数直接在 `CFG = SysIDConfig(...)` 中配置，
`filter_cutoff_hz=None` 可关闭滤波，恢复原始数据及原始角度差分。

50 Hz 是起始设置，并非针对实测数据调好的值；激励频段应低于截止频率。
双向滤波的幅频响应是单次滤波的平方，端点可能有瞬态，应保留采集前后的静止段。
启用滤波时至少需要 16 个样本。设置 `timestamp_grid_tolerance_s=0.001` 后，
脚本从首帧起按采样序号检查时间戳。每帧与 2 ms 网格的偏差在 1 ms 以内时，
使用网格时间，保留原有帧数和各列采样值。偏差超限时检查采样率和丢帧情况。
使用其他采样率时请相应调整 `sample_rate_hz`，网格容差最多为半个采样周期。
将容差设为 `None` 时，滤波直接检查原始相邻时间间隔，允许 5% 抖动。
