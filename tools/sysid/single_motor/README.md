# 单电机辨识

在项目根目录采集固件 `Sysid_log`。数据区为小端 `uint32_t` 加四个 `float`，共 20 字节。包含帧头、长度、CRC 和帧尾的完整帧为 25 字节。
`--target single_motor` 自动使用这个长度，固件的 `config.data_len` 或 `sizeof(Sysid_log)` 应为 20。
采集工具按标称 1000 Hz 检查串口带宽，8N1 最低需要 250000 波特率，默认使用 921600。

```bash
.venv/bin/python -m tools.sysid.record_serial --target single_motor --out logs/single_motor/unloaded_chirp.csv
```

CSV 表头为 `timestamp,tau_ref,q_fdb,dq_fdb,tau_fdb`。`timestamp` 保留固件的 `uint32_t` 微秒时间戳，1000 Hz 下相邻时间戳约差 1000。
`q_fdb` 为连续多圈角度（rad），`dq_fdb` 为角速度（rad/s），`tau_ref` 和 `tau_fdb` 分别为目标和反馈扭矩（N·m）。
目标与反馈扭矩使用相同的正方向和轴侧。
每轮采集写一个文件。辨识按实际时间间隔积分，1 ms 间隔下按默认设置推进两个 0.5 ms 物理子步。
重复时间戳保留最后一帧，正常 `uint32_t` 回绕会自动展开。采集重启或超过 `simulation.max_gap_s` 的缺口需要分段。
带 `time` 列的同格式 CSV 默认使用秒。旧列名 `timestamp,ref_torque,position,velocity[,feedback_torque]` 默认也按秒读取。
旧版用毫秒写入 `timestamp` 的日志可在对应的记录配置中设 `timestamp_unit: ms`。

## 选择辨识模式、参数和优化器

在 [config.yaml](config.yaml) 中编辑 `fit.mode` 及其对应配置，然后运行脚本。

```bash
.venv/bin/python -m tools.sysid.single_motor.motor_sysid --config tools/sysid/single_motor/config.yaml
```

| `fit.mode` | 配置块 | 可拟合参数 | `optimizer.method` |
| --- | --- | --- | --- |
| `dynamics` | `fit.dynamics` | `armature`、`damping`、`frictionloss`、`time_constant`、`torque_scale` | `differential_evolution`、`cma_es` |
| `ideal` | `fit.dynamics` | `armature`、`damping`、`frictionloss`、`torque_scale` | `differential_evolution`、`cma_es` |
| `torque_response` | `fit.torque_response` | `time_constant`、`torque_scale`、`delay_s` | `least_squares`、`differential_evolution`、`cma_es` |

在 `parameters` 中写单值以固定参数，写 `[下限, 上限]` 以拟合参数。相同上下界也表示固定。全部固定时，脚本直接回放并计算误差。`ideal` 模式将时间常数设为零。`cma_es` 只有一个待拟合参数时会自动使用差分进化。`identified_params.yaml` 记录实际使用的 `optimizer` 及 `fitted_parameters`。

下面的配置用 CPU 最小二乘拟合时间常数和延迟，增益固定为 `1.0`。每条训练日志用前 2 秒拟合，其余样本用于验证。

```yaml
fit:
  mode: torque_response
  torque_response:
    fit_until_s: 2.0
    parameters:
      time_constant: [0.001, 0.05]
      torque_scale: 1.0
      delay_s: [0.0, 0.02]
    optimizer:
      method: least_squares
```

差分进化和 CMA-ES 可设置 `population_size`、`max_iterations`、`seed`，CMA-ES 还可设置 `sigma`。`least_squares` 可设置 `max_nfev` 和 `delay_starts`。通过 `fit.dynamics.optimizer.device` 选择 `cpu`、`cuda` 或 `cuda:N`。`workers` 设置联合辨识的 MuJoCo CPU 进程数。力矩响应拟合在 CPU 上运行。

### 力矩响应

目标函数使用 `tau_ref` 到 `tau_fdb` 的扭矩残差。脚本对延迟后的命令做线性插值，按实测转速计算限幅，再按实际采样间隔推进一阶响应。起始力矩使用首帧反馈，也可在数据条目里指定 `initial_torque`。`delay_s` 是命令到反馈的等效延迟，单位为秒。

省略 `fit_until_s` 时，用整条训练日志拟合。`datasets.validation` 可配置独立验证日志。输出默认写入 `tools/sysid/results/single_motor/torque_response/`。`metrics.yaml` 记录力矩 RMSE 和限幅样本数，对照 CSV 用 `used_for_fit` 标记进入目标函数的样本。

### 机械参数和力矩响应联合辨识

仿真使用 `tau_ref` 和仿真转速计算力矩限幅，观测量按 `loss.weights` 和 `loss.scales` 配置。某项权重为零时，该项只输出回放误差。省略 `fit.dynamics.parameters.torque_scale` 时使用 `motor.torque_scale`。拟合 `torque_scale` 需给扭矩损失正权重，并使用含未饱和力矩变化的反馈日志。

`armature` 为扣除 YAML 指定附加载荷后的等效转动惯量（kg·m²），`damping` 为黏性阻尼（N·m·s/rad），`frictionloss` 为库仑摩擦力矩（N·m）。若训练 MJCF 已建模了随轴转动部件的惯量，填入关节 `armature` 时要扣除这部分。`time_constant` 单位为秒。

输出默认写入 `tools/sysid/results/single_motor/`，包含参数、RMSE、拟合曲线和对照 CSV。`--output` 可指定输出目录。`--ideal`、`--torque-response`、`--device` 和 `--fit-until-s` 也可临时覆盖配置，旧版 YAML 的顶层 `bounds`、`optimizer` 和 `torque_response` 可继续读取。
