# 左腿闭链系统辨识

脚本读取固定基座的左腿 MJCF、悬空静置姿态和实机 CSV，用 MuJoCo 联合回放并拟合：

| MJCF 元素 | 辨识参数 | 当前 v1 模型 |
| --- | --- | --- |
| `joint` | `damping`、`frictionloss`、`armature` | `left_front1_joint`、`left_rear1_joint`、`left_spring2_joint` |
| `equality/connect` | `anchor` 的 x、y [m] | `site1`、`site2`、`site3` |
| 编码器零点 | `q_front_offset`、`q_rear_offset` [rad] | 所有日志共用一组前后关节的常量偏移 |

转动关节的三个动力学参数分别使用 N·m·s/rad、N·m、kg·m²。滑动关节分别使用 N·s/m、N、kg。
其余从动关节和轮轴的动力学参数使用源 MJCF 的值。默认共拟合 17 项参数。
`anchor` 使用 `body1` 的局部坐标，z 沿用源 MJCF 的值。每组候选坐标都重新编译 MJCF，由 MuJoCo 根据模型参考姿态计算对应的 `body2` 局部连接点。[MuJoCo XML 文档](https://mujoco.readthedocs.io/en/3.3.5/XMLreference.html#equality-connect)

## 数据

固定车身并使腿悬空，记录实际施加的减速器输出端力矩与同步的关节状态。原有串口 CSV 可以直接使用。

| CSV 列 | 含义 |
| --- | --- |
| `time` | 时间 [s]，严格递增 |
| `torque_front`、`torque_rear` | 主动关节输出端力矩 [N·m] |
| `q_front`、`q_rear` | 主动关节角度 [rad]，正方向与 MJCF 一致，零点可有偏移 |
| `dq_front`、`dq_rear` | 可选，主动关节角速度 [rad/s] |
| `q_wheel`、`dq_wheel`、`torque_wheel` | 可选，轮轴连续角度 [rad]、角速度 [rad/s]、输出端力矩 [N·m]。提供力矩时同时提供角度或速度 |
| `q_front2`、`q_front3`、`q_front4`、`q_rear2`、`q_spring1`、`q_spring2` | 可选，从动关节位置。对应速度列用 `dq_` 前缀，滑动关节 `spring2` 使用 m 和 m/s |

提供位置但缺少速度时，脚本对位置求导。开启 `filter_cutoff_hz` 后，脚本对力矩和已有速度低通，求导前也会低通位置，位置观测本身保持原值。
当前配置按 500 Hz 对齐时间网格，容差为 1 ms。对其他采集可调整 `sample_rate_hz` 和 `timestamp_grid_tolerance_s`，或将容差设为 `None` 后使用原始相对时间。
关节力矩方向通过 `*_torque_sign` 设置，主动电机沿用 MJCF 中的力矩限幅。
零点偏移的符号定义为 `q_model = q_csv + offset`。按日志初始化时，先将候选偏移加到首帧主动关节角度，再求解闭链。比较轨迹时将仿真角度转回 CSV 坐标系。常量偏移只作用于主动关节位置。

在多个腿部构型下采集动静态数据，并改变前后主动关节的激励方向、速度和加速度。从动关节观测可补充闭链几何信息。轮轴力矩和观测可用于左腿回放，也可用[双轮辨识脚本](../wheels/SYSID_WHEELS_README.md)单独拟合轮轴阻尼和摩擦。

## 运行

当前 `CFG` 指向 `ngxy_infantry_v1/mjcf/left_leg.xml`、`suspended_initial_state_v1.npz` 和 `left_leg_multisin_angle.csv`。换数据时编辑脚本顶部的配置块。

```bash
.venv/bin/python tools/sysid/left_leg/sysid_left_leg.py
```

脚本依赖 `mujoco[sysid]`、SciPy、NumPy 和 Matplotlib。如需重建静置初态，把 `tools/sysid/settle_suspended_robot.py` 的 `CFG.model` 指向同版本整车 `model.xml`，将 `CFG.out` 设为这里使用的 NPZ 路径，再运行该脚本。

- 默认每条日志均匀取最多 8 个 2 s 窗口，分别用首帧的主动关节和可用的轮轴观测初始化。按候选 anchor 和零点偏移重新求解闭链被动关节位置和速度。静置 NPZ 给出闭链软约束误差，`reference_joint_positions` 用于选择构型。
- `window_seconds=None` 会完整回放每条日志。固定初态实验可同时设置 `initialize_from_log=False`，从保存的姿态和零初速开始。
- `active_upper_bounds` 和 `slide_upper_bounds` 分别用于主动关节和气弹簧滑动关节，顺序为 damping、frictionloss、armature。初值来自 MJCF，`joint_initial_values` 可按 `<joint>.<field>` 覆盖。每个 anchor 的 x、y 默认允许在 MJCF 初值周围调整 ±5 mm。
- `fit_angle_offsets=True` 默认拟合前后两个零点偏移，初值为 0，搜索范围为 ±`angle_offset_bound_rad`（默认 ±0.05 rad）。若输入角度已完成零点标定，可设为 `False`。
- `prior_weight` 约束搜索向初值偏离的幅度。气弹簧默认使用 [标称力模型](../../../assets/robot/gas_spring.py)，如需联合拟合预紧力，设置 `fit_spring_preload=True`。

## 结果

默认写入 `tools/sysid/results/left_leg_full/`。

| 文件 | 内容 |
| --- | --- |
| `left_leg_closed_chain.xml` | 含拟合参数的独立左腿 MJCF，网格路径指向源资源目录 |
| `identified_params.npz` | 动力学参数使用 `<joint>.<field>`，anchor 使用 `<equality>.anchor.x` 和 `<equality>.anchor.y`，零点偏移使用 `q_front_offset` 和 `q_rear_offset` |
| `params_x_0.yaml`、`params_x_hat.yaml` | 参数初值、边界和估计值 |
| `fit_summary.json` | 主动关节零点偏移、数据残差雅可比的有效秩、弱约束或耦合参数、触及边界的参数及各窗口拟合前后 RMSE |
| `fit_curves_*.png` | 每条日志首个窗口的实测与回放曲线 |

有效秩和弱约束标记基于拟合点附近的灵敏度，只使用观测残差。参数触及边界时，也应结合激励和拟合曲线判断该值的可信度。
零点偏移与闭链 anchor 可能耦合。检查报告中两类参数的弱约束标记，可以判断当前数据对各参数的约束程度。

在 Python 中加载导出的 XML 后，调用 `tools.sysid.gas_spring.enable_gas_springs(model)` 启用气弹簧。零点偏移保存在 NPZ/YAML 中，用于编码器坐标转换，MJCF 使用模型坐标。实时校验工具读取偏移后以编码器坐标显示拟合模型。加载旧版 NPZ 时，已移出辨识范围的关节参数沿用源 MJCF，缺省零点偏移为 0，anchor z 沿用源 MJCF 的值。

```bash
.venv/bin/python -m tools.sysid.validate_live --target left_leg --params tools/sysid/results/left_leg_full/identified_params.npz
```
