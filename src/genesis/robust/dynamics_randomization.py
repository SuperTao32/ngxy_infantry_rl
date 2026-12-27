"""动力学参数在物理 reset 采样；外力按物理步调度，任务交接保持随机状态。"""

from copy import deepcopy
import math

import torch

from assets.robot.gas_spring import GAS_SPRING_COMPONENT_JOINT_NAMES

from ..motor import FirstOrderDCMotor


MOTOR_NAMES = ("joint_kp", "joint_kd", "wheel_kd", "joint_force_limit", "wheel_force_limit")
SPRING_NAMES = ("preload_force", "stiffness", "quadratic_stiffness", "damping")
ACTIVE_JOINT_PARAMS = ("armature", "frictionloss", "damping")
EXTENDED_GROUPS = (
    "base_mass", "com_displacement", "motor_strength", "motor_offset", "actuator_response",
    "gas_spring", "active_joints", "passive_joints", "push",
)


def default_push_cfg():
    return {
        "enabled": True,
        "targets": ["base", "left_wheel", "right_wheel"],
        "interval_s_range": [3.0, 8.0],  # 相邻脉冲起点之间的间隔
        "duration_s": 0.02,
        "force_x_range": [-30.0, 30.0],  # N，世界坐标系三轴独立采样
        "force_y_range": [-30.0, 30.0],
        "force_z_range": [-30.0, 30.0],
    }


def default_dynamics_randomization_cfg(*, enabled=False):
    """倍率相对于模型/当前控制模式的标称值；每次返回独立配置。"""
    return {
        "enabled": enabled,
        "strength": 1.0,  # 0=标称模型，1=完整随机化范围；课程可覆盖
        "push": default_push_cfg(),
        "friction": {"enabled": True, "ratio_range": [0.6, 2.0]},
        "base_mass": {"enabled": True, "added_mass_range": [-1.0, 2.0]},  # kg
        "com_displacement": {"enabled": True, "displacement_range": [-0.02, 0.02]},  # m, xyz 独立
        "motor_strength": {"enabled": True, "ratio_range": [0.8, 1.0]},  # 每台电机独立，增益和力矩上限共用倍率
        "motor_offset": {"enabled": True, "offset_range": [-0.05, 0.05]},  # rad，腿部编码器反馈减偏移，物理目标加偏移
        "actuator_response": {
            "enabled": True,
            # 纯延迟按腿、轮两组采样，时间常数逐电机独立采样。
            "joint_delay_offset_range_s": [-0.002, 0.004],
            "wheel_delay_offset_range_s": [-0.002, 0.004],
            "joint_time_constant_ratio_range": [0.8, 1.2],
            "wheel_time_constant_ratio_range": [0.8, 1.2],
        },
        "active_joints": {
            "enabled": True,
            # 四腿电机和双轮各自的 MJCF 标称参数倍率，标称为零的项仍为零。
            "armature_ratio_range": [0.7, 1.2],
            "frictionloss_ratio_range": [0.8, 1.2],
            "damping_ratio_range": [0.8, 1.2],
        },
        "passive_joints": {
            "enabled": True,
            "frictionloss_range": [0.001, 0.05],  # 被动铰链库仑摩擦，N·m
            "damping_range": [0.001, 0.05],  # 被动铰链黏性阻尼，N·m·s/rad
            "overrides": {},  # joint_name -> 单独的 frictionloss_range / damping_range
        },
        "gas_spring": {
            "enabled": True,
            "preload_force_range": [0.9, 1.1],
            "stiffness_range": [0.9, 1.1],
            "quadratic_stiffness_range": [1.0, 1.0],
            "damping_range": [1.0, 1.0],
        },
    }


class DynamicsRandomizationManager:
    def __init__(self, config=None):
        self.config = default_dynamics_randomization_cfg()
        # 已保存的第一版配置缺少这些组时，不悄悄改变原实验的随机化分布。
        for name in EXTENDED_GROUPS:
            self.config[name]["enabled"] = False
        raw = {} if config is None else deepcopy(config)
        self._check_keys(raw, self.config, "domain_rand")
        for name, value in raw.items():
            if isinstance(self.config[name], dict):
                self._check_keys(value, self.config[name], f"domain_rand.{name}")
                self.config[name].update(value)
            else:
                self.config[name] = value
        self._validate_range(self.config["friction"]["ratio_range"], "friction.ratio_range")
        self.friction_enabled = self.config["enabled"] and self.config["friction"]["enabled"]
        for name in EXTENDED_GROUPS:
            setattr(self, f"{name}_enabled", self.config["enabled"] and self.config[name]["enabled"])
        self._validate_range(self.config["base_mass"]["added_mass_range"], "base_mass.added_mass_range", positive=False)
        self._validate_range(self.config["com_displacement"]["displacement_range"], "com_displacement.displacement_range", positive=False)
        self._validate_range(self.config["motor_offset"]["offset_range"], "motor_offset.offset_range", positive=False)
        self._validate_range(self.config["motor_strength"]["ratio_range"], "motor_strength.ratio_range")
        self._actuators = {}
        self.motor_time_constants = {}
        for key, limits in self.config["actuator_response"].items():
            if key != "enabled":
                self._validate_range(limits, f"actuator_response.{key}", positive=key.endswith("ratio_range"))
        for name in SPRING_NAMES:
            self._validate_range(self.config["gas_spring"][f"{name}_range"], f"gas_spring.{name}_range")
        for name in ACTIVE_JOINT_PARAMS:
            key = f"{name}_ratio_range"
            self._validate_range(self.config["active_joints"][key], f"active_joints.{key}")
        self.armature_enabled = (
            self.active_joints_enabled and tuple(self.config["active_joints"]["armature_ratio_range"]) != (1., 1.)
        )
        self._validate_passive_config()
        self.strength = self._validate_strength(self.config["strength"])
        self.push = PushRandomizer(self.config["push"], enabled=self.config["enabled"])

    @staticmethod
    def _validate_strength(value):
        value = float(value)
        if not 0.0 <= value <= 1.0:
            raise ValueError("domain_rand.strength must be in [0, 1]")
        return value

    def apply_curriculum(self, values):
        """只更新后续 reset 的采样强度，不改当前回合参数或原始完整范围。"""
        self._check_keys(values, {"strength"}, "domain_rand curriculum")
        self.strength = self._validate_strength(values.get("strength", self.config["strength"]))

    def _validate_passive_config(self):
        cfg = self.config["passive_joints"]
        keys = ("frictionloss_range", "damping_range")
        for joint_name, values in cfg["overrides"].items():
            self._check_keys(values, keys, f"passive_joints.overrides.{joint_name}")
        for values in (cfg, *cfg["overrides"].values()):
            for key in keys:
                if key in values:
                    self._validate_range(values[key], f"passive_joints.{key}", positive=False)
                    if values[key][0] < 0:
                        raise ValueError(f"passive_joints.{key} must be nonnegative")

    @staticmethod
    def _check_keys(values, allowed, name):
        unknown = set(values).difference(allowed)
        if unknown:
            raise ValueError(f"unsupported {name} keys: {sorted(unknown)}")

    @staticmethod
    def _validate_range(values, name, *, positive=True):
        lower, upper = values
        if not (math.isfinite(lower) and math.isfinite(upper) and lower <= upper and (not positive or lower > 0)):
            condition = "0 < lower <= upper" if positive else "lower <= upper"
            raise ValueError(f"domain_rand.{name} requires finite {condition}")

    def bind(self, *, robot, friction_entities, motor_params, joint_indices, wheel_indices, num_envs, batched_dofs,
             base_link=None, spring_params=None, num_springs=0, passive_joint_names=(), passive_indices=None,
             push_links=None, dt=0.02):
        """在 scene.build 和 DOF 索引就绪后绑定；标称值不可从随机化后的参数反推。"""
        self.robot = robot
        self.friction_entities = tuple(friction_entities)
        self.joint_indices = joint_indices
        self.wheel_indices = wheel_indices
        self.batched_dofs = batched_dofs
        if self.base_mass_enabled or self.com_displacement_enabled:
            self.base_link_indices = [base_link.idx_local]
            self.nominal_base_mass = float(base_link.get_mass())
            if self.base_mass_enabled and self.nominal_base_mass + self.config["base_mass"]["added_mass_range"][0] <= 0:
                raise ValueError("base mass plus the minimum added mass must remain positive")
        self.nominal_motor_params = {name: motor_params[name].clone() for name in MOTOR_NAMES}
        self.motor_values = {name: value.expand(num_envs, -1).clone() for name, value in self.nominal_motor_params.items()}
        reference = motor_params["joint_kp"]
        self.env_ids = torch.arange(num_envs, device=reference.device)
        self.episode_strength = reference.new_zeros(num_envs)
        self._parameters_initialized = torch.zeros(num_envs, dtype=torch.bool, device=reference.device)
        self.friction_ratio = torch.ones((num_envs, 1), device=reference.device, dtype=reference.dtype)
        self.added_mass = torch.zeros_like(self.friction_ratio)
        self.com_displacement = torch.zeros((num_envs, 1, 3), device=reference.device, dtype=reference.dtype)
        # 与策略动作同序。两组视图始终指向同一批次的倍率，供 1 kHz 电机模型直接读取。
        counts = (len(joint_indices), len(wheel_indices))
        self.motor_strengths = reference.new_ones((num_envs, sum(counts)))
        self.joint_motor_strengths, self.wheel_motor_strengths = self.motor_strengths.split(counts, dim=1)
        self.motor_offsets = torch.zeros_like(self.motor_values["joint_kp"])
        self._motor_offsets_fixed = False
        self._bind_springs(spring_params, num_springs, num_envs, reference)
        self._bind_active_joints()
        self._bind_passive_joints(passive_joint_names, passive_indices, num_envs, reference)
        self.push.bind(solver=robot.solver, links={} if push_links is None else push_links,
                       dt=dt, num_envs=num_envs, reference=reference)

    def create_actuator(self, group, torque, *, dt, time_constant_s, delay_s, dc_motor):
        max_delay_s = None
        if self.actuator_response_enabled:
            upper_offset = self.config["actuator_response"][f"{group}_delay_offset_range_s"][1]
            max_delay_s = delay_s + max(0.0, upper_offset)
        elif dc_motor is None and time_constant_s == 0.0 and delay_s == 0.0:
            return None
        motor = FirstOrderDCMotor(
            torque, dt=dt, time_constant_s=time_constant_s, delay_s=delay_s, dc_motor=dc_motor, max_delay_s=max_delay_s,
        )
        if self.actuator_response_enabled:
            self._actuators[group] = motor
            self.motor_time_constants[group] = torch.full_like(torque, time_constant_s)
        return motor

    def _bind_active_joints(self):
        self.active_joint_values = {}
        self.nominal_active_joint_values = {}
        if not self.active_joints_enabled:
            return
        if not self.batched_dofs and len(self.env_ids) > 1:
            raise ValueError("active_joints requires batched DOF parameters for multiple environments")
        self.active_indices = torch.cat([
            torch.as_tensor(indices, device=self.env_ids.device) for indices in (self.joint_indices, self.wheel_indices)
        ])
        for name in ACTIVE_JOINT_PARAMS:
            baseline = getattr(self.robot, f"get_dofs_{name}")(self.active_indices)
            nominal = baseline.expand_as(self.motor_strengths).clone()
            self.nominal_active_joint_values[name] = nominal
            self.active_joint_values[name] = nominal.clone()

    def _bind_passive_joints(self, names, indices, num_envs, reference):
        self.passive_joint_names = tuple(names)
        self.passive_indices = indices
        self.passive_joint_values = {}
        self.nominal_passive_joint_values = {}
        self.passive_joint_ranges = {}
        cfg = self.config["passive_joints"]
        unknown = set(cfg["overrides"]).difference(names)
        if unknown & GAS_SPRING_COMPONENT_JOINT_NAMES:
            model_joints = {joint.name for joint in self.robot.joints}
            unknown -= GAS_SPRING_COMPONENT_JOINT_NAMES - model_joints
        if unknown:
            raise ValueError(f"passive_joints overrides contain unknown or controlled joints: {sorted(unknown)}")
        if not self.passive_joints_enabled:
            return
        for name in ("frictionloss", "damping"):
            key = f"{name}_range"
            self.passive_joint_ranges[name] = reference.new_tensor([
                cfg["overrides"].get(joint_name, {}).get(key, cfg[key]) for joint_name in names
            ])
            baseline = getattr(self.robot, f"get_dofs_{name}")(indices)
            self.passive_joint_values[name] = baseline.expand(num_envs, -1).clone()
            self.nominal_passive_joint_values[name] = self.passive_joint_values[name].clone()

    def _bind_springs(self, params, num_springs, num_envs, reference):
        self.nominal_spring_params = {}
        self.gas_spring_scales = {}
        self.gas_spring_values = {}
        if num_springs == 0:
            return
        if params is None:
            if self.gas_spring_enabled:
                raise ValueError("gas spring randomization requires nominal spring_params")
            return
        self._check_keys(params, SPRING_NAMES, "spring_params")
        for name in SPRING_NAMES:
            nominal = float(params[name])
            self.nominal_spring_params[name] = nominal
            self.gas_spring_values[name] = reference.new_full((num_envs, num_springs), nominal)
            self.gas_spring_scales[name] = reference.new_ones((num_envs, num_springs))

    @staticmethod
    def _sample(limits, reference):
        lower, upper = limits
        # 固定范围不消耗随机数，关闭随机化也不会改变原来的采样序列。
        if lower == upper:
            return torch.full_like(reference, lower)
        return torch.empty_like(reference).uniform_(lower, upper)

    def _sample_scaled(self, limits, reference, *, nominal):
        if self.strength == 0:
            return torch.full_like(reference, nominal)
        sampled = self._sample(limits, reference)
        return sampled if self.strength == 1 else nominal + self.strength * (sampled - nominal)

    def reset(self, env_ids=None):
        """仅重采样所选环境；调用者必须传入整数 ID，任务阶段切换不得调用。"""
        env_ids = self.env_ids if env_ids is None else env_ids
        if env_ids.numel() == 0:
            return
        parameter_ids = env_ids
        if not self.config["enabled"] or self.strength == 0:
            # Parameter setters are expensive with many terrain entities. Once
            # nominal parameters are applied, another nominal episode need not
            # rewrite them. A previously randomized episode must still restore
            # its nominal values when the curriculum strength returns to zero.
            needs_write = ~self._parameters_initialized[env_ids] | (self.episode_strength[env_ids] != 0)
            parameter_ids = env_ids[needs_write]
        self.episode_strength[env_ids] = self.strength if self.config["enabled"] else 0.0
        if parameter_ids.numel():
            self._randomize_rigids(parameter_ids)
            self._randomize_controls(parameter_ids)
            self._randomize_gas_springs(parameter_ids)
            self._randomize_active_joints(parameter_ids)
            self._randomize_passive_joints(parameter_ids)
            self._parameters_initialized[parameter_ids] = True
        # External force timers belong to episodes even if parameters are reused.
        self.push.reset(env_ids, strength=self.strength)

    def before_step(self):
        self.push.before_step()

    def _randomize_active_joints(self, env_ids):
        if not self.active_joints_enabled:
            return
        if not self.strength:
            # 初始状态已有 MJCF 标称值，只有从随机化恢复标称值时才重算惯量。
            env_ids = env_ids[self._parameters_initialized[env_ids]]
            if not env_ids.numel():
                return
        cfg = self.config["active_joints"]
        for name, values in self.active_joint_values.items():
            if name == "armature" and not self.armature_enabled:
                continue
            nominal = self.nominal_active_joint_values[name][env_ids]
            ratio = self._sample_scaled(cfg[f"{name}_ratio_range"], nominal, nominal=1.0)
            sampled = nominal * ratio
            setter = getattr(self.robot, f"set_dofs_{name}")
            if self.batched_dofs:
                setter(sampled, self.active_indices, envs_idx=env_ids)
            else:
                setter(sampled[0], self.active_indices)
            values[env_ids] = sampled

    def _randomize_passive_joints(self, env_ids):
        if not self.passive_joints_enabled:
            return
        for name, values in self.passive_joint_values.items():
            limits = self.passive_joint_ranges[name]
            lower, upper = limits[:, 0], limits[:, 1]
            nominal = self.nominal_passive_joint_values[name][env_ids]
            if self.strength == 0:
                sampled = nominal
            else:
                sampled = lower + (upper - lower) * torch.rand_like(values[env_ids])
                if self.strength != 1:
                    sampled = nominal + self.strength * (sampled - nominal)
            getattr(self.robot, f"set_dofs_{name}")(sampled, self.passive_indices, envs_idx=env_ids)
            values[env_ids] = sampled

    def _randomize_gas_springs(self, env_ids):
        if not self.gas_spring_enabled:
            return
        # 每环境、每根弹簧、每项参数独立采样，始终从标称值计算，避免重复 reset 累乘。
        for name, scales in self.gas_spring_scales.items():
            sampled = self._sample_scaled(self.config["gas_spring"][f"{name}_range"], scales[env_ids], nominal=1.0)
            scales[env_ids] = sampled
            self.gas_spring_values[name][env_ids] = self.nominal_spring_params[name] * sampled

    def _randomize_rigids(self, env_ids):
        if self.friction_enabled:
            ratios = self._sample_scaled(self.config["friction"]["ratio_range"], self.friction_ratio[env_ids], nominal=1.0)
            self.friction_ratio[env_ids] = ratios
            # Genesis 接触摩擦取双方系数的 max。两侧使用同一倍率，才能同时降低/提高摩擦。
            for entity in self.friction_entities:
                entity.set_friction_ratio(ratios.expand(-1, entity.n_links).contiguous(), envs_idx=env_ids)
        if self.base_mass_enabled:
            values = self._sample_scaled(self.config["base_mass"]["added_mass_range"], self.added_mass[env_ids], nominal=0.0)
            self.robot.set_mass_shift(values, self.base_link_indices, envs_idx=env_ids)
            self.added_mass[env_ids] = values
        if self.com_displacement_enabled:
            values = self._sample_scaled(self.config["com_displacement"]["displacement_range"], self.com_displacement[env_ids], nominal=0.0)
            self.robot.set_COM_shift(values, self.base_link_indices, envs_idx=env_ids)
            self.com_displacement[env_ids] = values

    def _randomize_controls(self, env_ids):
        if self.motor_strength_enabled:
            self.motor_strengths[env_ids] = self._sample_scaled(self.config["motor_strength"]["ratio_range"], self.motor_strengths[env_ids], nominal=1.0)
            for name in MOTOR_NAMES:
                self._write_motor_param(name, env_ids)
        if self.motor_offset_enabled and not self._motor_offsets_fixed:
            self.motor_offsets[env_ids] = self._sample_scaled(self.config["motor_offset"]["offset_range"], self.motor_offsets[env_ids], nominal=0.0)
        if self._actuators:
            # 用双精度计算延迟，避免整数拍边界受单精度舍入影响。
            reference = self.episode_strength[env_ids].double()
            cfg = self.config["actuator_response"]
            for group, motor in self._actuators.items():
                offset = self._sample_scaled(cfg[f"{group}_delay_offset_range_s"], reference, nominal=0.0)
                constants = self.motor_time_constants[group]
                ratio = self._sample_scaled(cfg[f"{group}_time_constant_ratio_range"], constants[env_ids], nominal=1.0)
                sampled = motor.time_constant_s * ratio
                constants[env_ids] = sampled
                motor.set_response(env_ids, delay_s=(motor.delay_s + offset).clamp_min_(0.0), time_constant_s=sampled)

    def set_fixed_motor_offsets(self, offsets):
        """为各腿电机设置固定的关节零点偏移（rad），物理 reset 时保留。"""
        values = self.motor_offsets.new_tensor(offsets)
        if values.shape != self.motor_offsets.shape[1:] or not values.isfinite().all():
            raise ValueError("Leg motor bias must contain one finite radian value per joint.")
        self.motor_offsets.copy_(values)
        self._motor_offsets_fixed = True

    def correct_joint_feedback(self, joint_pos, selected):
        """随机和固定零点遵循同一符号约定，只修正测量缓冲区。"""
        if self.motor_offset_enabled or self._motor_offsets_fixed:
            joint_pos[selected] -= self.motor_offsets[selected]

    def offset_joint_targets(self, targets, selected=slice(None)):
        """rad 偏移在动作延迟之后、几何限位之前加入；轮速目标保持原单位。"""
        return targets + self.motor_offsets[selected] if self.motor_offset_enabled or self._motor_offsets_fixed else targets

    def _write_motor_param(self, name, ids):
        # 同时缩放 PD 增益和力矩限幅，等价于 strength * clip(PD, ±nominal_limit)。
        # Genesis 内置控制与一阶执行器共用相同的逐电机参数。
        if name.startswith("wheel_"):
            indices, strengths = self.wheel_indices, self.wheel_motor_strengths
        else:
            indices, strengths = self.joint_indices, self.joint_motor_strengths
        applied = self.nominal_motor_params[name] * strengths[ids]
        kwargs = {"envs_idx": ids} if self.batched_dofs else {}
        values = applied.contiguous() if self.batched_dofs else applied[0]
        if name.endswith("force_limit"):
            self.robot.set_dofs_force_range(-values, values, indices, **kwargs)
        elif name.endswith("kp"):
            self.robot.set_dofs_kp(values, indices, **kwargs)
        else:
            self.robot.set_dofs_kv(values, indices, **kwargs)
        self.motor_values[name][ids] = applied

    def diagnostics(self, env_idx=0):
        return {
            "domain_rand_strength": self.strength,
            "domain_rand_episode_strength": self.episode_strength[env_idx].detach().clone(),
            "friction_ratio": self.friction_ratio[env_idx, 0].detach().clone(),
            "added_mass_kg": self.added_mass[env_idx, 0].detach().clone(),
            "com_displacement_m": self.com_displacement[env_idx, 0].detach().clone(),
            "motor_strength": self.motor_strengths[env_idx].detach().clone(),
            **{f"{group}_time_constant_s": value[env_idx].detach().clone() for group, value in self.motor_time_constants.items()},
            **{f"active_joint_{name}": value[env_idx].detach().clone() for name, value in self.active_joint_values.items()},
            "joint_motor_offsets_rad": self.motor_offsets[env_idx].detach().clone(),
            **{f"gas_spring_{name}_scale": value[env_idx].detach().clone() for name, value in self.gas_spring_scales.items()},
            **{f"gas_spring_{name}": value[env_idx].detach().clone() for name, value in self.gas_spring_values.items()},
            "passive_joint_names": self.passive_joint_names,
            **{f"passive_joint_{name}": value[env_idx].detach().clone() for name, value in self.passive_joint_values.items()},
            **self.push.diagnostics(env_idx),
        }


class PushRandomizer:
    """独立于 PPO episode 时钟；只有物理 reset 才重置当前脉冲和倒计时。"""

    def __init__(self, config, *, enabled):
        self.config = config
        self.enabled = enabled and config["enabled"]
        self.targets = tuple(config["targets"])
        for name in ("interval_s_range", "force_x_range", "force_y_range", "force_z_range"):
            DynamicsRandomizationManager._validate_range(config[name], f"push.{name}", positive=False)
        duration = float(config["duration_s"])
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("push.duration_s must be finite and positive")
        if config["interval_s_range"][0] < duration:
            raise ValueError("push interval must be at least duration_s, so pulses cannot overlap")

    def bind(self, *, solver, links, dt, num_envs, reference):
        self.solver = solver
        # solver API 要全局 link 索引；由环境按配置的 link 名称解析。
        self.link_indices = [links[name].idx for name in self.targets] if self.enabled else []
        self.dt = dt
        self.duration_steps = max(1, math.ceil(self.config["duration_s"] / dt - 1e-9))
        self.env_ids = torch.arange(num_envs, device=reference.device)
        self.steps_until_next = torch.zeros_like(self.env_ids)
        self.steps_remaining = torch.zeros_like(self.env_ids)
        self.target_index = torch.full_like(self.env_ids, -1)
        self.force = reference.new_zeros((num_envs, 3))
        self.strength = reference.new_ones(num_envs)
        self.last_applied_force = torch.zeros_like(self.force)
        self.last_applied_target = torch.full_like(self.env_ids, -1)

    def _sample_intervals(self, env_ids):
        low, high = self.config["interval_s_range"]
        if low == high:
            return torch.full_like(env_ids, max(self.duration_steps, math.ceil(low / self.dt - 1e-9)))
        seconds = self.force.new_empty((env_ids.numel(),)).uniform_(low, high)
        return torch.ceil(seconds / self.dt - 1e-9).long().clamp_min(self.duration_steps)

    def reset(self, env_ids, *, strength=1.0):
        if not self.enabled or env_ids.numel() == 0:
            return
        self.strength[env_ids] = strength
        self.steps_until_next[env_ids] = self._sample_intervals(env_ids) if strength > 0 else 0
        self.steps_remaining[env_ids] = 0
        self.force[env_ids] = 0
        self.target_index[env_ids] = -1
        self.last_applied_force[env_ids] = 0
        self.last_applied_target[env_ids] = -1

    def before_step(self):
        """每个 scene.step 前调用一次；Genesis 在整个控制步结束后自动清除外力。"""
        if not self.enabled:
            return
        self.last_applied_force.zero_()
        self.last_applied_target.fill_(-1)
        eligible = self.strength > 0
        self.steps_until_next -= eligible.long()
        due = self.env_ids[(self.steps_until_next <= 0) & eligible]
        if due.numel():
            count = due.numel()
            for axis, name in enumerate(("force_x_range", "force_y_range", "force_z_range")):
                low, high = self.config[name]
                self.force[due, axis] = (
                    self.force.new_full((count,), low) if low == high
                    else self.force.new_empty((count,)).uniform_(low, high)
                )
            self.force[due] *= self.strength[due, None]
            self.target_index[due] = torch.randint(len(self.targets), (count,), device=due.device)
            self.steps_remaining[due] = self.duration_steps
            self.steps_until_next[due] = self._sample_intervals(due)
        # 按目标分组调用，支持不同环境在同一拍被推不同的轮子。
        for target, link_idx in enumerate(self.link_indices):
            ids = self.env_ids[(self.steps_remaining > 0) & (self.target_index == target)]
            if not ids.numel():
                continue
            forces = self.force[ids]
            self.solver.apply_links_external_force(
                forces[:, None, :], links_idx=[link_idx], envs_idx=ids,
                ref="link_com", local=False,
            )
            self.last_applied_force[ids] = forces
            self.last_applied_target[ids] = target
        self.steps_remaining.sub_(1).clamp_min_(0)

    def diagnostics(self, env_idx):
        target = int(self.last_applied_target[env_idx])
        return {
            "push_target": None if target < 0 else self.targets[target],
            "push_force_world_N": self.last_applied_force[env_idx].detach().clone(),
            "push_steps_remaining": int(self.steps_remaining[env_idx]),
            "push_steps_until_next": int(self.steps_until_next[env_idx]),
        }
