"""传感器随机化：配置解析、IMU/编码器测量，以及 ToF 安装误差。

阅读顺序：默认配置 → 配置校验与解析 → IMU/编码器管理 → ToF 运行时。
配置解析不创建测量状态；两个运行时类分别按控制步和 ToF 测距帧更新。
本模块不依赖 Genesis、MuJoCo 或射线查询实现。
"""

from copy import deepcopy
import math

import torch

GYRO_ERROR_KEYS = ("gyro_noise", "gyro_bias", "gyro_random_walk")
IMU_ERROR_KEYS = (*GYRO_ERROR_KEYS, "gravity_noise")
ENCODER_CHANNELS = ("joint_pos", "joint_vel", "wheel_vel")


# 默认配置：每次调用返回独立字典；幅度均使用物理单位。


def default_sensor_randomization_cfg(*, enabled=False):
    """幅度是待实机标定的起点；位置 rad，角速度 rad/s，重力投影无量纲。"""
    return {
        "enabled": enabled,
        "strength": 1.0,
        "tof": default_tof_randomization_cfg(),
        "imu": {
            # gyro_bias 可用标量、三轴固定值或按环境、按轴采样的 [min, max]（rad/s）。
            "gyro_noise": 0.02,
            "gyro_bias": [-0.005, 0.005],
            "gyro_random_walk": 0.00001,
            # actor 重力投影的高斯白噪声标准差，可用标量或 XYZ 三轴值。
            "gravity_noise": 0.005,
        },
        "joint_pos": {"enabled": True, "std": 0.001},
        "joint_vel": {"enabled": True, "std": 0.05, "resolution_rad_s": 0.0},
        "wheel_vel": {"enabled": True, "std": 0.5, "resolution_rad_s": 0.0},
    }


def default_tof_randomization_cfg():
    """测距和位置用米，安装角用度；范围按环境/传感器/轴独立采样。"""
    return {
        "enabled": True,
        "std_m": 0.01,
        "bias_range_m": [-0.01, 0.01],
        "position_range_m": [[-0.005, 0.005] for _ in range(3)],
        "rotation_range_deg": [[-2.0, 2.0] for _ in range(3)],
    }


# 配置解析：合并旧配置、检查形状/单位范围，不分配运行时 Tensor。


def _validate_finite(value, name, *, nonnegative=False):
    if not math.isfinite(value) or (nonnegative and value < 0):
        raise ValueError(f"{name} must be finite" + (" and nonnegative" if nonnegative else ""))


def _validate_range(bounds, name):
    lower, upper = bounds
    if not (math.isfinite(lower) and math.isfinite(upper) and lower <= upper):
        raise ValueError(f"{name} must contain finite lower <= upper")


def _validate_strength(value, name):
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")


def _validate_imu_config(cfg):
    for key in IMU_ERROR_KEYS:
        value = cfg[key]
        if key == "gyro_bias" and isinstance(value, (list, tuple)) and len(value) == 2:
            _validate_range(value, "sensors.imu.gyro_bias")
            continue
        values = value if isinstance(value, (list, tuple)) else (value,)
        if isinstance(value, (list, tuple)) and len(values) != 3:
            raise ValueError(f"Invalid sensors.imu.{key} shape")
        for item in values:
            _validate_finite(item, f"sensors.imu.{key}", nonnegative=not key.endswith("bias"))


def _validate_axis_ranges(ranges, name):
    if len(ranges) != 3:
        raise ValueError(f"{name} must contain three [min, max] ranges")
    for bounds in ranges:
        _validate_range(bounds, name)


def _merge_sensor_config(config):
    """逐组补齐默认值；拒绝未知键，复制嵌套值以免修改调用方配置。"""
    result = default_sensor_randomization_cfg()
    result["tof"]["enabled"] = False
    for key, value in (config or {}).items():
        if isinstance(result[key], dict):
            if value.keys() - result[key].keys():
                raise ValueError(f"Invalid sensors.{key} options")
            result[key].update(deepcopy(value))
        else:
            result[key] = value
    return result


def resolve_sensor_randomization_cfg(config=None):
    """返回独立、完整且已校验的配置；旧存档缺少 ToF 时保持关闭。"""
    cfg = _merge_sensor_config(config)
    cfg["tof"] = resolve_tof_randomization_cfg(cfg["tof"])
    _validate_strength(cfg["strength"], "sensors.strength")
    _validate_imu_config(cfg["imu"])
    for name in ENCODER_CHANNELS:
        _validate_finite(cfg[name]["std"], f"sensors.{name}.std", nonnegative=True)
    for name in ("joint_vel", "wheel_vel"):
        _validate_finite(cfg[name]["resolution_rad_s"], f"sensors.{name}.resolution_rad_s", nonnegative=True)
    return cfg


def resolve_tof_randomization_cfg(value=None):
    """ToF 后端也可单独解析本组配置；未声明时不自动开启随机化。"""
    cfg = default_tof_randomization_cfg()
    cfg["enabled"] = False
    if value is not None:
        if value.keys() - cfg.keys():
            raise ValueError("Invalid sensors.tof options")
        cfg.update(deepcopy(value))
    _validate_finite(cfg["std_m"], "sensors.tof.std_m", nonnegative=True)
    _validate_range(cfg["bias_range_m"], "sensors.tof.bias_range_m")
    for name in ("position_range_m", "rotation_range_deg"):
        _validate_axis_ranges(cfg[name], f"sensors.tof.{name}")
    return cfg


# IMU/编码器运行时：课程控制幅度，陀螺仪误差由后端模拟。


class SensorRandomizationManager:
    """先 bind/bind_imu，再更新测量；组装观测时只读取 measurements。

    编码器每次读出时独立采样高斯白噪声，标准差随课程强度缩放。
    ToF 共用此处的 config/strength，但由 ToFRandomization 独立管理采样状态。
    """

    def __init__(self, config=None):
        self.config = resolve_sensor_randomization_cfg(config)
        self.strength = float(self.config["strength"]) if self.config["enabled"] else 0.0
        self.measurements = {}
        self.imu = None
        gyro_bias = self.config["imu"]["gyro_bias"]
        self._gyro_bias_range = gyro_bias if isinstance(gyro_bias, (list, tuple)) and len(gyro_bias) == 2 else None
        self._gyro_bias_samples = None
        self._gravity_noise = self.config["imu"]["gravity_noise"]
        if isinstance(self._gravity_noise, (list, tuple)) and not any(self._gravity_noise):
            self._gravity_noise = 0.0

    def set_enabled(self, enabled, env_ids):
        """运行时切换噪声。重新开启时从新的偏置和零漂移开始。"""
        if self.config["enabled"] == enabled:
            return
        self.config["enabled"] = enabled
        self.apply_curriculum({})
        if self.imu is not None:
            self.imu._shared_metadata._cur_random_walk.zero_()
            if enabled:
                self.reset_imu(env_ids)

    def apply_curriculum(self, values):
        """只覆盖幅度；总开关仍由配置/命令行控制，已有测量在下一拍更新。"""
        unknown = set(values).difference({"strength"})
        if unknown:
            raise KeyError(f"Unsupported sensor_noise curriculum keys: {sorted(unknown)}")
        strength = values.get("strength", self.config["strength"])
        _validate_strength(strength, "sensor_noise.strength")
        previous = self.strength
        self.strength = float(strength) if self.config["enabled"] else 0.0
        if self.strength == previous:
            return
        if self.imu is not None:
            self._update_imu_amplitudes()

    # 编码器：控制步、延迟子步和复位共用同一测量路径。

    def bind(self, true_values):
        self.measurements = {name: torch.empty_like(true_values[name]) for name in ENCODER_CHANNELS}

    def quantize_velocity(self, name, velocity):
        """Actor 和显式控制器共用速度分辨率，课程仅缩放随机噪声。"""
        channel = self.config[name]
        step = channel["resolution_rad_s"]
        if not (self.config["enabled"] and channel["enabled"] and step):
            return velocity
        # 达妙默认每 rad/s 为 45.5 格，乘倒数可避免正满量程除法舍入到前一码。
        ticks = velocity * (1.0 / step)
        if name == "joint_vel":
            # 达妙截断编码、2047 码对零，原始码 0 和 4095 保留满量程。
            ticks.add_(0.5).floor_()
            ticks.masked_fill_(ticks <= -2047, -2047.5).clamp_max_(2047.5)
        else:
            ticks.round_()
        return ticks.mul_(step)

    def update(self, true_values, env_ids=None):
        selected = slice(None) if env_ids is None else env_ids
        for name, measured in self.measurements.items():
            truth = true_values[name][selected]
            channel = self.config[name]
            if self.strength and channel["enabled"] and channel["std"]:
                truth = truth + torch.randn_like(truth) * (channel["std"] * self.strength)
            if name in ("joint_vel", "wheel_vel"):
                truth = self.quantize_velocity(name, truth)
            measured[selected] = truth

    # IMU：重力投影直接加噪，陀螺仪参数在绑定或课程变化时同步到后端。

    def measure_projected_gravity(self, projected_gravity):
        """每次采集 actor 观测时独立加噪，保留原始投影供 critic 和奖励使用。"""
        if not self.strength:
            return projected_gravity
        if isinstance(self._gravity_noise, (list, tuple)):
            self._gravity_noise = projected_gravity.new_tensor(self._gravity_noise)
        elif isinstance(self._gravity_noise, (int, float)) and not self._gravity_noise:
            return projected_gravity
        return projected_gravity + torch.randn_like(projected_gravity) * (self._gravity_noise * self.strength)

    def gyro_options(self):
        result = {}
        for key in GYRO_ERROR_KEYS:
            value = self.config["imu"][key]
            if key == "gyro_bias" and self._gyro_bias_range is not None:
                value = 0.0  # 绑定后由每个环境的重置采样提供。
            result[key] = [self.strength * item for item in value] if isinstance(value, (tuple, list)) else self.strength * value
        return result

    def bind_imu(self, imu):
        """在 Genesis scene.build 后绑定，使用公开 setter 更新幅度。"""
        self.imu = imu
        # 当前 Genesis 将单个 IMU 的参数 expand 到批次，公开 setter 写入时会
        # 命中 stride=0 的重叠存储。仅在绑定时实体化这三个共享参数 Tensor。
        metadata = imu._shared_metadata
        for name in ("noise", "bias", "random_walk"):
            setattr(metadata, name, getattr(metadata, name).clone())
        if self._gyro_bias_range is not None:
            self._gyro_bias_samples = metadata.bias.new_zeros((metadata.bias.shape[0], 3))
        self._update_imu_amplitudes()

    def reset_imu(self, env_ids):
        """为重置环境采样三轴陀螺仪偏置。"""
        samples = self._gyro_bias_samples
        if samples is None or not self.config["enabled"]:
            return None
        values = samples.new_empty((env_ids.numel(), 3)).uniform_(*self._gyro_bias_range)
        samples[env_ids] = values
        if self.strength:
            self._set_imu_amplitude("bias", self.gyro_options())
            return values * self.strength
        return None

    def _update_imu_amplitudes(self):
        options = self.gyro_options()
        for kind in ("noise", "bias", "random_walk"):
            self._set_imu_amplitude(kind, options)

    def _set_imu_amplitude(self, kind, options):
        value = options[f"gyro_{kind}"]
        # Genesis IMU 的公开 setter 使用 acc/gyro/mag 九轴顺序。
        gyro = value if isinstance(value, (list, tuple)) else [value] * 3
        values = [0.0] * 3 + gyro + [0.0] * 3
        samples = self._gyro_bias_samples
        if kind == "bias" and samples is not None and self.strength:
            # Genesis 1.2.3 的 setter 写入整个批次，保留未重置环境的已采样值。
            values = samples.new_tensor(values).repeat(samples.shape[0], 1)
            values[:, 3:6] = samples * self.strength
        getattr(self.imu, f"set_{kind}")(values)


# ToF 运行时：每回合固定安装/偏置，新测距帧独立添加白噪声。


def sanitize_tof_distances(distances, cfg):
    """最近交点不在量程内或不存在时统一返回 max_range_m。"""
    lo, hi = cfg["min_range_m"], cfg["max_range_m"]
    valid = torch.isfinite(distances) & (distances >= lo) & (distances < hi)
    return torch.where(valid, distances, hi)


class ToFRandomization:
    """reset 采样每环境/每传感器误差，measure 只处理本次发布的测距帧。

    bias 的形状为 (环境, 传感器)，position/rotation_deg 的末维是三轴。
    安装位置和四元数供后端改变射线；白噪声使用当前强度，回合误差保持 reset 时的值。
    """

    def __init__(self, cfg, num_envs, num_sensors, *, device=None, dtype=torch.float32):
        self.cfg = resolve_tof_randomization_cfg(cfg)
        self.bias = torch.zeros((num_envs, num_sensors), device=device, dtype=dtype)
        self.position = self.bias.new_zeros((num_envs, num_sensors, 3))
        self.rotation_deg = torch.zeros_like(self.position)
        self.rotation_quat = self.bias.new_zeros((num_envs, num_sensors, 4))
        self.rotation_quat[..., 0] = 1
        self.mount_active = False

    def reset(self, env_ids=None, *, strength=1.0):
        """安装位姿与测距偏置只在 reset 缩放和采样，课程变化不移动当前安装。"""
        selected = slice(None) if env_ids is None else env_ids
        scale = strength if self.cfg["enabled"] else 0.0
        self._sample_episode_errors(selected, scale)
        self._update_mount_state(selected)

    def measure(self, distances, tof_cfg, env_ids=None, *, strength=1.0):
        """输入是选中环境的原始米制距离；无回波保留最大量程标记。"""
        clean = sanitize_tof_distances(distances, tof_cfg)
        if not self.cfg["enabled"]:
            return clean
        selected = slice(None) if env_ids is None else env_ids
        measured = clean + self.bias[selected]
        if strength and self.cfg["std_m"]:
            measured = measured + torch.randn_like(clean) * (self.cfg["std_m"] * strength)
        measured = measured.clamp(tof_cfg["min_range_m"], tof_cfg["max_range_m"])
        return torch.where(clean < tof_cfg["max_range_m"], measured, clean)

    def _sample_episode_errors(self, selected, scale):
        for buffer, name in ((self.bias, "bias_range_m"), (self.position, "position_range_m"), (self.rotation_deg, "rotation_range_deg")):
            bounds = buffer.new_tensor(self.cfg[name])
            low, high = bounds[..., 0], bounds[..., 1]
            if scale and torch.any(high != low):
                buffer[selected] = (low + torch.rand_like(buffer[selected]) * (high - low)) * scale
            else:
                buffer[selected] = low * scale

    def _update_mount_state(self, selected):
        self.mount_active = bool(torch.any(self.position != 0) | torch.any(self.rotation_deg != 0))
        # 安装误差绕 mounting link 的 X/Y/Z 轴，R = Rz(yaw) Ry(pitch) Rx(roll)。
        half = torch.deg2rad(self.rotation_deg[selected]) / 2
        cr, cp, cy = half.cos().unbind(-1)
        sr, sp, sy = half.sin().unbind(-1)
        self.rotation_quat[selected] = torch.stack(
            (
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ),
            dim=-1,
        )
