"""在策略发布和底层控制器读取之间调度完整动作。"""

import torch


def resolve_action_delay_substeps(value):
    return resolve_delay_substeps(value, "action_delay_substeps")


def resolve_delay_substeps(value, key):
    if (
        not isinstance(value, (list, tuple)) or len(value) != 2
        or any(type(step) is not int for step in value)
        or not 0 <= value[0] <= value[1]
    ):
        raise ValueError(f"{key} must contain two integers with 0 <= min <= max")
    return tuple(value)


def add_action_delay_argument(parser):
    parser.add_argument(
        "--action-delay-substeps", type=int, nargs=2, metavar=("MIN", "MAX"),
        help="policy-to-apply delay in 1 ms low-level ticks (inclusive, sampled once per action)",
    )


def apply_action_delay_argument(parser, env_cfg, bounds):
    if bounds is not None:
        try:
            env_cfg["action_delay_substeps"] = list(resolve_action_delay_substeps(bounds))
        except ValueError as error:
            parser.error(str(error))
        env_cfg["simulate_action_latency"] = True


class PolicyActionQueue:
    def __init__(self, bounds, actions):
        self.min_steps, self.max_steps = resolve_action_delay_substeps(bounds)
        self._pending_actions = actions.new_zeros((self.max_steps + 1, *actions.shape))
        # 槽位对应交付拍，槽内记录动作的发布拍。同拍交付时后发布的动作覆盖先发布的动作。
        self._pending_ticks = torch.full(self._pending_actions.shape[:2], -1, dtype=torch.long, device=actions.device)
        self._applied_actions = torch.zeros_like(actions)
        self._applied_ticks = torch.full_like(self._pending_ticks[0], -1)
        self._env_ids = torch.arange(actions.shape[0], device=actions.device)
        self._tick = 0

    def enqueue(self, actions):
        """每次策略发布时为每个环境采样一次，腿和轮共享交付时刻。"""
        delay = self.min_steps
        if self.min_steps != self.max_steps:
            delay = torch.randint(self.min_steps, self.max_steps + 1, self._env_ids.shape, device=actions.device)
        slot = (self._tick + delay) % len(self._pending_actions)
        self._pending_actions[slot, self._env_ids] = actions
        self._pending_ticks[slot, self._env_ids] = self._tick

    def advance(self):
        """每个底层拍读取到期动作，保持最近应用的动作并丢弃迟到的旧动作。"""
        slot = self._tick % len(self._pending_actions)
        pending_ticks = self._pending_ticks[slot]
        ready = pending_ticks > self._applied_ticks
        torch.where(ready[:, None], self._pending_actions[slot], self._applied_actions, out=self._applied_actions)
        torch.maximum(self._applied_ticks, pending_ticks, out=self._applied_ticks)
        pending_ticks.fill_(-1)
        self._tick += 1
        return self._applied_actions

    def reset(self, env_ids):
        self._pending_ticks[:, env_ids] = -1
        self._applied_ticks[env_ids] = -1
        self._applied_actions[env_ids] = 0.0
