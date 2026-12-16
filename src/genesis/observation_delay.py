"""以物理子步为单位随机延迟 actor 观测。"""

import torch

from .action_delay import resolve_delay_substeps


DEFAULT_OBS_DELAY_SUBSTEPS = (1, 2)


def add_obs_delay_substeps_argument(parser):
    parser.add_argument(
        "--obs-delay-substeps", type=int, nargs=2, metavar=("MIN", "MAX"),
        help="uniform actor observation delay in physics substeps (inclusive, 1 ms per substep by default)",
    )


def apply_obs_delay_substeps_argument(parser, obs_cfg, bounds):
    if bounds is not None:
        try:
            obs_cfg["obs_delay_substeps"] = list(resolve_delay_substeps(bounds, "obs_delay_substeps"))
        except ValueError as error:
            parser.error(str(error))
        obs_cfg["random_delay"] = True


class ObservationDelay:
    def __init__(self, bounds, num_envs, device, substeps_per_control):
        self.min_steps, self.max_steps = resolve_delay_substeps(bounds, "obs_delay_substeps")
        self.substeps_per_control = substeps_per_control
        # 只采集延迟范围可能命中的子步相位；控制周期边界由 update 写入。
        self.capture_substeps = frozenset(
            substep for substep in range(1, substeps_per_control)
            if self.min_steps + (-substep - self.min_steps) % substeps_per_control <= self.max_steps
        )
        self._env_ids = torch.arange(num_envs, device=device)
        self._lag = torch.zeros_like(self._env_ids)
        self._history = None
        self._cursor = 0
        self._pending_resets = []

    def reset(self, env_ids):
        self._pending_resets.append(env_ids)

    def record_substep(self, substep, observations):
        row = (self._cursor + substep) % len(self._history)
        self._history[row].copy_(observations)

    def update(self, observations, *, advance):
        """发布一拍观测；只有完成控制周期时才重新采样延迟。"""
        if self._history is None:
            self._history = observations.repeat(self.max_steps + 1, 1, 1)
            self._pending_resets.clear()
            return observations

        if advance:
            self._cursor = (self._cursor + self.substeps_per_control) % len(self._history)
            if self.min_steps == self.max_steps:
                self._lag.fill_(self.min_steps)
            else:
                self._lag = torch.randint(self.min_steps, self.max_steps + 1, self._env_ids.shape, device=observations.device)
        self._history[self._cursor].copy_(observations)
        for env_ids in self._pending_resets:
            self._history[:, env_ids] = observations[env_ids]
        self._pending_resets.clear()

        rows = (self._cursor - self._lag) % len(self._history)
        return self._history[rows, self._env_ids]
