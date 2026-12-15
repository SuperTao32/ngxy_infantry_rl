"""按物理子步延迟策略动作。"""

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
        help="uniform command delay in physics substeps (inclusive, 2 ms per substep at the default control rate)",
    )


def apply_action_delay_argument(parser, env_cfg, bounds):
    if bounds is not None:
        try:
            env_cfg["action_delay_substeps"] = list(resolve_action_delay_substeps(bounds))
        except ValueError as error:
            parser.error(str(error))
        env_cfg["simulate_action_latency"] = True


class SubstepActionDelay:
    def __init__(self, bounds, actions, num_joints):
        self.min_steps, self.max_steps = resolve_action_delay_substeps(bounds)
        self.history = actions.new_zeros((self.max_steps + 1, *actions.shape))
        self.env_ids = torch.arange(actions.shape[0], device=actions.device)
        self.num_joints = num_joints
        self._cursor = 0

    def advance(self, actions):
        """保存当前指令，并为每个环境的腿和轮分别读出延迟后的指令。"""
        cursor = self._cursor
        self.history[cursor].copy_(actions)
        self._cursor = (cursor + 1) % len(self.history)
        if self.min_steps == self.max_steps:
            return self.history[(cursor - self.min_steps) % len(self.history)]

        lag = torch.randint(self.min_steps, self.max_steps + 1, (2, len(self.env_ids)), device=actions.device)
        rows = (cursor - lag) % len(self.history)
        joints = self.history[rows[0], self.env_ids, :self.num_joints]
        wheels = self.history[rows[1], self.env_ids, self.num_joints:]
        return torch.cat((joints, wheels), dim=1)

    def reset(self, env_ids):
        self.history[:, env_ids] = 0.0
