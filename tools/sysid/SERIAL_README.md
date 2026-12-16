# 串口保存 CSV

接收单片机 `UartSend_Send` 发送的固定长度二进制包。
按小端 MCU、32 位 IEEE 754 float 解析，使用 `--data-len` 匹配固件的
`config.data_len`。腿、双轮和通用模式默认 28 字节，单电机默认 20 字节。
前缀由 `s` 和配置的长度字节生成，帧长自动计算为 `data_len + 5`，
CRC 位于偏移 `data_len + 2`，帧尾位于偏移 `data_len + 4`。
以下是腿和双轮使用的 28 字节数据布局：

| 字节偏移 | 长度 | 内容 |
| --- | --- | --- |
| 0 | 1 | 帧头 `s`（0x73） |
| 1 | 1 | 数据长度 28（0x1C） |
| 2 | 4 | `uint32_t time_ms` |
| 6 | 8 | `float ref_q[2]`（腿）或 `float ref_dq[2]`（双轮） |
| 14 | 8 | `float q[2]` |
| 22 | 8 | `float dq[2]` |
| 30 | 2 | 固件 CRC16，低字节在前 |
| 32 | 1 | 帧尾 `e`（0x65） |

CRC 覆盖偏移 1～29（`txbuf + 1`，`data_len + 1 = 29` 字节），
按 `soft_crc.c` 的实际配置计算：多项式 0x1021，反射实现使用 0x8408，
初值 0xFFFF，无最终异或。虽然固件函数名为 `CRC16_Modbus_calc`，
其默认配置并非标准 Modbus 的 0x8005（反射后 0xA001）。
默认配置生成前缀 `73 1C`；更改 `--data-len` 后长度字节及帧尾位置随之变化，
数据中的 `s` 或 `e` 不作为分隔符。CRC 不包含帧头、CRC 本身和帧尾。
CRC 初值固定为 `soft_crc_Init()` 中使用的 0xFFFF。
用提供的 C 实现交叉验证：`123456789` 的 CRC 为 0x6F91。

在项目根目录运行 `uv sync` 安装项目依赖，再用 `--target` 选择本次采集对象。

```bash
uv sync
.venv/bin/python tools/sysid/record_serial.py --target left_leg --port /dev/ttyUSB0
.venv/bin/python tools/sysid/record_serial.py --target right_leg --port /dev/ttyUSB0
.venv/bin/python tools/sysid/record_serial.py --target wheels --port /dev/ttyUSB0
```

| `--target` | 默认输出文件 | CSV 表头 |
| --- | --- | --- |
| `left_leg` | `logs/sysid/left_leg_YYYYMMDD_HHMMSS.csv` | `time,ref_q_front,ref_q_rear,q_front,q_rear,dq_front,dq_rear` |
| `right_leg` | `logs/sysid/right_leg_YYYYMMDD_HHMMSS.csv` | `time,ref_q_front,ref_q_rear,q_front,q_rear,dq_front,dq_rear` |
| `wheels` | `logs/sysid/wheels_YYYYMMDD_HHMMSS.csv` | `time,ref_dq_left,ref_dq_right,q_left,q_right,dq_left,dq_right` |
| `single_motor` | `logs/sysid/single_motor_YYYYMMDD_HHMMSS.csv` | `timestamp,tau_ref,q_fdb,dq_fdb,tau_fdb` |

腿和双轮数据的数组下标 0 和 1 分别对应前、后关节，或左、右轮。时间戳后的前两个浮点字段为对应的控制参考量。采集脚本按 `--target` 写入表头。省略 `--target` 时使用
`serial_YYYYMMDD_HHMMSS.csv` 文件名和关节表头。
可用 `--out logs/sysid/wheels_forward.csv` 指定路径。Windows 将串口改为
`--port COM3`。按 Ctrl+C 保存退出，已有文件不会被覆盖。

通用模式的自定义数据长度按 `uint32_t time_ms + float32 数组` 解析，支持 4～252 字节的 4 的倍数，
列名自动生成为 `time,value_0,value_1,...`，共 `data_len / 4` 列。
若数据包含其他类型或填充，需要同步修改解析布局，不能只调整长度。
每次采集使用一个固定的 `data_len`。常规模式将 `time_ms` 除以 1000 保存为秒，所有模式均直接保存其他字段。
参考角度和实测角度的单位为 rad，参考轮速和实测角速度的单位为 rad/s。
`single_motor` 模式读取 20 字节数据区（前缀 `73 14`，完整帧 25 字节），保留固件的 `uint32_t` 微秒时间戳。
四个浮点字段依次为 `tau_ref`、`q_fdb`、`dq_fdb`、`tau_fdb`，文件可直接用于[单电机辨识](single_motor/README.md)。

接收端处理拆包和粘包，CRC 或帧尾校验失败后重新寻找前缀，丢弃非有限浮点数。
每次采集只生成一个数据 CSV，每秒刷新文件，并在终端汇总保存帧数、CRC 错误、帧尾错误、
非法数值、丢弃字节和时间回退次数。
接收端接受重复时间戳、周期抖动和缺帧造成的正向时间跳变。时间回退计入统计，CSV 仍保留对应数据。
正常 `uint32_t` 回绕由单电机辨识脚本展开。固件重启后需分段辨识。

腿和双轮默认按 500 Hz 估算，33 字节帧在 8N1 下至少需要 165000 波特率。单电机默认按 1000 Hz 估算，25 字节帧至少需要 250000 波特率。
默认波特率为 921600，采集工具的波特率应与固件一致。`--sample-rate-hz` 可覆盖带宽估算频率，实际发送频率由固件决定。

## 查看离线辨识的拟合曲线

默认 28 字节采集帧生成的 CSV 可直接用于[单腿辨识](legs/SYSID_LEG_README.md#采集数据)、[双轮辨识](wheels/SYSID_WHEELS_README.md#csv-数据格式)和回放。

例如，对以 500 Hz 采集的单腿参考角度日志，可以指定对应侧和采样频率。

```bash
.venv/bin/python tools/sysid/legs/sysid_leg.py --leg left --data logs/sysid/left_leg.csv --sample-rate-hz 500
```

对于双轮数据，在双轮辨识脚本的 `CFG.data` 中填写 CSV 路径后运行。

```bash
.venv/bin/python tools/sysid/wheels/sysid_wheels.py
```

每条输入 CSV 会在 `tools/sysid/results/<target>/` 下生成一张 `fit_curves_*.png`，
终端会打印图像路径。图中叠加参与拟合的实测曲线、初始参数的仿真曲线和拟合后参数的仿真曲线。
左右腿图包含前后关节的角度和角速度，双轮图包含左右轮角速度。

## 回放闭环日志

```bash
.venv/bin/python -m tools.sysid.replay --target left_leg --log logs/sysid/left_leg_pd.csv --sample-rate-hz 500
.venv/bin/python -m tools.sysid.replay --target wheels --log logs/sysid/wheels_pd.csv --no-vis --start 2 --end 4
```

`--target` 可选 `left_leg`、`right_leg` 或 `wheels`。未指定 `--log` 时，脚本从 `--log-dir` 下选择与对象匹配且含参考列的 CSV。回放加载所选对象的辨识配置，默认使用结果目录的 `identified_params.npz`，没有结果时使用辨识初始参数。可用 `--params` 和 `--model` 指定配套文件。

回放使用与辨识相同的 MuJoCo 位置 PD 或轮速反馈、初态和采样设置。即使选择中间区间，仿真也从日志首帧推进。图形模式在同一个窗口显示 MuJoCo 仿真画面、曲线和回放控件。点击 **Play** 开始播放，可切换日志、暂停、循环、调节倍速和编辑辨识参数。应用参数后从首帧重新计算，再播放选择的区间。`--no-vis` 直接在终端打印各观测量的 RMSE。

## 实时验证辨识参数

先运行相应的辨识脚本生成 `identified_params.npz`，按辨识时的悬空工况准备实车。
在电机开始动作前打开实时验证窗口。串口由一个进程独占，先退出同一串口上的采集程序。

```bash
uv sync
.venv/bin/python -m tools.sysid.validate_live --target left_leg --port /dev/ttyUSB0
```

`--target` 支持 `left_leg`、`right_leg`、`wheels`，须与固件正在发送的对象一致。
默认从对应辨识脚本的输出目录加载参数，也可通过 `--params /path/to/identified_params.npz` 指定。
串口沿用采集工具的 921600 波特率、CRC 和默认 28 字节数据区。运行实时验证时，固件需在时间戳后的前两个浮点字段里发送实测力矩，单位为 N·m。用 `--baud` 调整波特率，
用 `--window` 调整滚动窗口的秒数，默认 8 秒。关闭图窗退出。

图中叠加实测、原始 MJCF 和辨识后的角度及速度，下方显示送入两个模型的同一组力矩。
工具从串口接收实测力矩，沿用配置中的力矩方向、模型约束和初态规则。
腿用串口段首帧的实测主动关节角度求解闭链初态，气弹簧使用与左右腿离线辨识共用的标称曲线。轮从首帧角度开始，连续轮角用 rad。腿和轮的初始速度均为零。
后续实测角度和速度用于比较，仿真状态按实测力矩独立推进。横轴按 MCU 时间对齐，
每个间隔保持上一帧力矩，在线曲线直接使用串口数据。
MCU 时间回退或相邻有效帧间隔超过 100 ms 时开始新段，清空曲线并重置仿真；
通过 `--max-gap-ms` 可调整间隔阈值。开始采集时让实车悬空静止，使记录首帧与仿真的零初速一致。
