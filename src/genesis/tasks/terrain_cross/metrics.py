"""按越障结果统计成功率。在线训练与历史日志使用相同的计数口径。"""

from collections import deque

import torch
import torch.distributed as dist

from ..metrics import TaskMetrics


WINDOW = 100
RATE_NAMES = ("overall_pct", "start_pct", "after_start_pct")


def success_layout(groups):
    """TensorBoard Custom Scalars 中每张图叠加三条百分比曲线。"""
    charts = {}
    for group in ("all", *groups):
        tags = [f"terrain_success/{group}/{name}" for name in RATE_NAMES]
        charts["全部地形" if group == "all" else group] = ["Multiline", tags]
    return {f"地形跨越（近 {WINDOW} 轮，%）": charts}


class SuccessWindow:
    def __init__(self, groups):
        self.groups = tuple(groups)
        self.history = deque(maxlen=WINDOW)

    def update(self, completed, alignment_failures, successes):
        # 同一批已经结算的尝试。起步与结束可能跨轮，不能直接用本轮 attempts 作分母。
        self.history.append(torch.stack((completed, alignment_failures, successes), dim=1))
        totals = torch.stack(tuple(self.history)).sum(dim=0)
        rows = torch.cat((totals.sum(dim=0, keepdim=True), totals))
        result = {}
        for group, (done, failed_before_start, passed) in zip(("all", *self.groups), rows.tolist()):
            if not done:
                continue
            started = done - failed_before_start
            prefix = f"terrain_success/{group}"
            result[f"{prefix}/overall_pct"] = 100 * passed / done
            result[f"{prefix}/start_pct"] = 100 * started / done
            if started:
                result[f"{prefix}/after_start_pct"] = 100 * passed / started
        return result


class TerrainCrossMetrics(TaskMetrics):
    def __init__(self, device, groups):
        super().__init__(device, groups)
        self.counts["alignment_failures"] = torch.zeros_like(self.counts["completed"])
        self.counts["alignment_timeouts"] = torch.zeros_like(self.counts["completed"])
        self.window = SuccessWindow(groups)

    def clear(self):
        super().clear()
        self.window.history.clear()

    def record(self, index, buffers, terrain_ids, terminated, align_timeout):
        self.start(buffers.attempt_event, terrain_ids)
        failed = buffers.failure_event > 0
        finished = (buffers.success_event > 0) | failed
        self.counts["alignment_failures"][index].add_((failed & ~buffers.started).sum())
        self.counts["alignment_timeouts"][index].add_((failed & align_timeout).sum())
        self.finish(finished, buffers.success, invalid=terminated, modes=terrain_ids)
        return finished

    def collect(self, prefix):
        if not self.groups:
            return {}
        # 每轮只通信一次。不同 GPU 和地形的样本量可能相差很大，先合并计数再求比例。
        counts = torch.stack(tuple(self.counts.values()))
        super().clear()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(counts)
        values = dict(zip(self.counts, counts.cpu()))
        result = self._format_counts(prefix, values)
        result.update(self.window.update(values["completed"], values["alignment_failures"], values["successes"]))
        return result
