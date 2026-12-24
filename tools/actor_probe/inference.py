"""读取实际策略推理的观测、动作和执行器目标。"""

from dataclasses import dataclass, replace
from math import isnan

import torch

from src.genesis.tasks.jump.config import MODE_NAMES


IMU_AXES = ("x", "y", "z")
IMU_UNITS = {
    "imu_ang_vel": "rad/s",
    "projected_gravity": "1",
}


@dataclass(frozen=True)
class ObservationRow:
    index: int
    name: str
    unit: str
    physical: float | None
    input: float


@dataclass(frozen=True)
class ActionRow:
    index: int
    name: str
    raw: float
    target: float
    applied: float | None
    unit: str
    feedback: float
    velocity: float


@dataclass(frozen=True)
class ActorProbeFrame:
    observations: tuple[ObservationRow, ...]
    actions: tuple[ActionRow, ...]


class ActorProbe:
    def __init__(self, env, policy, *, motor_targets=None):
        if env.num_envs != 1 or tuple(policy.obs_groups) != ("policy",):
            raise ValueError("Actor probe requires one robot and the actor observation group ['policy']")
        self.env = env
        self.policy = policy
        self.joint_names = tuple(env.env_cfg["joint_names"])
        self.wheel_names = tuple(env.env_cfg["wheel_names"])
        self.action_names = self.joint_names + self.wheel_names
        self.motor_targets = motor_targets if motor_targets is not None else self._genesis_motor_targets

    @torch.inference_mode()
    def reset(self, dones=None):
        self.policy.reset(dones)

    @torch.inference_mode()
    def sample(self, *, advance: bool = False) -> tuple[torch.Tensor, ActorProbeFrame]:
        """用当前观测推理一次；预览保留 GRU/LSTM 状态。"""
        preview_recurrent = self.policy.is_recurrent and not advance
        hidden_state = self.policy.get_hidden_state() if preview_recurrent else None
        captured = []

        def capture_input(_module, arguments):
            captured.append(arguments[0])

        # 读取网络内部归一化前的实际输入，沿用策略自己的观测拼接顺序。
        hook = self.policy.obs_normalizer.register_forward_pre_hook(capture_input)
        try:
            actions = self.policy(self.env.get_observations())
        finally:
            hook.remove()
            if preview_recurrent:
                self.policy.reset(hidden_state=hidden_state)

        (actor_input,) = captured
        frame = ActorProbeFrame(self._observation_rows(actor_input[0]), self._action_rows(actions))
        return actions, frame

    def read_applied(self, frame):
        """步进后读取环境实际下发的电机目标，包含动作延迟。"""
        targets = torch.cat((self.env.target_joint_pos, self.env.target_wheel_vel), dim=-1)[0].cpu().tolist()
        actions = tuple(replace(row, applied=target) for row, target in zip(frame.actions, targets, strict=True))
        return replace(frame, actions=actions)

    def _observation_rows(self, actor_input):
        env = self.env
        mixed_units = ("m/s", "rad/s", "m") + ("",) * len(MODE_NAMES)
        groups = {
            **{group: (IMU_AXES, unit, env.imu_vector_in_mount(getattr(env, group))[0]) for group, unit in IMU_UNITS.items()},
            "joint_pos": (self.joint_names, "rad", env.measured_joint_pos[0]),
            "joint_vel": (self.joint_names, "rad/s", env.measured_joint_vel[0]),
            "wheel_vel": (self.wheel_names, "rad/s", env.measured_wheel_vel[0]),
            "leg_length": (("left", "right"), "m", env.measured_leg_length[0]),
            "actions": (self.action_names, "", None),
            "commands": (("vx", "wz", "base_height", *MODE_NAMES), mixed_units, env.commands[0]),
            "jump_phase": (("sin_phase", "cos_phase", "sin_half_phase", "cos_half_phase"), "", None),
        }

        names, units, measurements = [], [], []
        for group, component in env.get_observation_components().items():
            if component.numel() == 0:
                continue
            physical = torch.full_like(component, torch.nan)
            if group == "tof_distance":
                sensors = env.tof_cfg["sensors"]
                history = env.tof_cfg["history_frames"]
                # ToFHistory 的展开顺序是传感器优先，每个传感器的历史从旧到新。
                labels = tuple(f"{sensor['name']}.t-{age}" for sensor in sensors for age in range(history - 1, -1, -1))
                unit = "m"
                # 历史只缓存限幅后的输入，米制距离只保留最新一帧。
                physical[history - 1::history] = env.tof_distances[0]
            else:
                labels, unit, measured = groups.get(group, (range(component.numel()), "", None))
                if measured is not None:
                    physical[:measured.numel()] = measured
            names.extend(f"{group}.{label}" for label in labels)
            units.extend((unit,) * len(labels) if isinstance(unit, str) else unit)
            measurements.append(physical)

        physical, inputs = torch.stack((torch.cat(measurements), actor_input)).cpu().tolist()
        return tuple(
            ObservationRow(index, name, unit, None if isnan(value) else value, actor_value)
            for index, (name, unit, value, actor_value) in enumerate(zip(names, units, physical, inputs, strict=True))
        )

    def _genesis_motor_targets(self, actions):
        env = self.env
        joint_actions, wheel_actions = actions.split((env.num_joints, env.num_wheels), dim=-1)
        joint_targets = joint_actions * env.env_cfg["joint_pos_scale"] + env.default_joint_pos
        joint_targets = env._constrain_joint_targets(env.domain_rand.offset_joint_targets(joint_targets))
        wheel_targets = wheel_actions * env.env_cfg["wheel_vel_scale"]
        return joint_targets, wheel_targets

    def _action_rows(self, actions):
        env = self.env
        joint_targets, wheel_targets = self.motor_targets(actions)
        targets = torch.cat((joint_targets, wheel_targets), dim=-1)
        feedback = torch.cat((env.measured_joint_pos, env.measured_wheel_vel), dim=-1)
        velocities = torch.cat((env.measured_joint_vel, env.measured_wheel_vel), dim=-1)
        raw, targets, feedback, velocities = torch.cat((actions, targets, feedback, velocities), dim=0).cpu().tolist()
        units = ("rad",) * len(self.joint_names) + ("rad/s",) * len(self.wheel_names)
        return tuple(
            ActionRow(index, name, action, target, None, unit, measured, velocity)
            for index, (name, unit, action, target, measured, velocity) in enumerate(
                zip(self.action_names, units, raw, targets, feedback, velocities, strict=True)
            )
        )
