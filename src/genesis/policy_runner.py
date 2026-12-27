"""PPO runner：保存环境课程及组件奖励配置。"""

from copy import deepcopy
import gc
import os
import time

import torch
from rsl_rl.utils import check_nan

from .tools.run_utils import load_runner_class
from .tasks.jump.config import MODE_NAMES
from .tasks.jump.phase import PHASE_ENCODING_DIM
from .tasks.terrain_cross.metrics import success_layout
from .terrains.registry import JUMP_STEPS
from .terrains.stages import active_terrain_types, terrain_weights_at_iteration


def _prime_jump_columns(normalizer, components):
    """给从未激活的跳跃列设置单位尺度，保留已有观测统计和全局样本数。"""
    if isinstance(normalizer, torch.nn.Identity):
        return True
    # 从零开始且一开始就启用跳跃时，首批 update 会完全覆盖初值，下一轮再检查。
    if normalizer.count.item() == 0:
        return False
    offset = 0
    fields = {}
    for name, values in components.items():
        width = values.shape[-1]
        fields[name] = slice(offset, offset + width)
        offset += width
    commands, phase = fields["commands"], fields["jump_phase"]
    if (commands.stop - commands.start != 3 + len(MODE_NAMES) or commands.stop != phase.start
            or phase.stop - phase.start != PHASE_ENCODING_DIM or offset != normalizer._mean.shape[-1]):
        raise ValueError("Jump observation layout does not match the policy normalizer")
    columns = slice(commands.stop - len(MODE_NAMES), phase.stop)
    mean = normalizer._mean[..., columns]
    var = normalizer._var[..., columns]
    std = normalizer._std[..., columns]
    unused = (mean == 0) & (var == 0) & (std == 0)
    # RSL-RL 使用 std + eps 作分母，下一批又通过 var 重算 std。
    scale = 1.0 - normalizer.eps
    var.masked_fill_(unused, scale**2)
    std.masked_fill_(unused, scale)
    return True


class PolicyRunner(load_runner_class()):
    def __init__(self, env, train_cfg, *args, workers=None, terrain_env_factory=None, **kwargs):
        self.workers = workers
        self.terrain_env_factory = terrain_env_factory
        self._terrain_cross_state = {}
        self._jump_normalizers_primed = False
        super().__init__(env, deepcopy(train_cfg), *args, **kwargs)

    def _prepare_jump_normalizers(self):
        if self._jump_normalizers_primed:
            return
        terrain = self.env.terrain
        if self.env.jump.config["probability"] <= 0 and not any(
            name in JUMP_STEPS and weight > 0 for name, weight in zip(terrain.sampling_types, terrain.weights)
        ):
            return
        actor_ready = _prime_jump_columns(self.alg.actor.obs_normalizer, self.env.obs_components)
        critic_ready = _prime_jump_columns(self.alg.critic.obs_normalizer, self.env.critic_obs_components)
        self._jump_normalizers_primed = actor_ready and critic_ready

    def _environment_state(self):
        state = self.env.training_state_dict()
        # 暂时移出场景的地形仍保留其独立奖励配置，之后重新启用或续训时恢复。
        self._terrain_cross_state.update(state.get("terrain_cross", {}))
        state["terrain_cross"] = deepcopy(self._terrain_cross_state)
        return state

    def _rebuild_terrain_scene(self, iteration):
        weights = terrain_weights_at_iteration(self.env.terrain.config, self.env.curriculum_cfg, iteration)
        if weights is None or active_terrain_types(weights) == self.env.terrain.built_types:
            return False
        state = self._environment_state()
        state["iteration"] = iteration
        if self.logger.writer is not None:
            self.save(os.path.join(self.logger.log_dir, f"model_{self.current_learning_iteration}.pt"))
        if self.is_distributed:
            torch.distributed.barrier()
        print(f"[terrain-build] iteration={iteration}; types={','.join(sorted(active_terrain_types(weights)))}", flush=True)
        # 在旧场景释放后创建新场景，避免两套物理环境同时驻留显存。
        self.env.scene.destroy()
        self.env = None
        gc.collect()
        if str(self.device).startswith("cuda"):
            torch.cuda.empty_cache()
        self.env = self.terrain_env_factory(iteration)
        self.logger.env_cfg = self.env.cfg
        with torch.inference_mode():
            self.env.load_training_state_dict(state)
            self.alg.actor.reset()
            self.alg.critic.reset()
            for name in ("cur_reward_sum", "cur_episode_length", "cur_ereward_sum", "cur_ireward_sum"):
                value = getattr(self.logger, name, None)
                if value is not None:
                    value.zero_()
        if self.is_distributed:
            torch.distributed.barrier()
        return True

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        # 分阶段建场和一次性建场共用采样前的跳跃归一化检查。
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(self.env.episode_length_buf, high=int(self.env.max_episode_length))
        obs = self.env.get_observations().to(self.device)
        self.alg.train_mode()
        if self.is_distributed:
            self.alg.broadcast_parameters()
        self.logger.init_logging_writer()
        start_it = self.current_learning_iteration
        total_it = start_it + num_learning_iterations
        if hasattr(self.logger.writer, "add_custom_scalars"):
            # 初始场景可能只有平地，布局还要包括后续课程切换时才创建的地形。
            groups = set(self.env.terrain_cross.names)
            stages = self.env.curriculum_cfg.get("stages", ()) if self.env.curriculum_cfg.get("enabled") else ()
            for stage in stages:
                if start_it <= stage["start_iteration"] < total_it:
                    groups.update(active_terrain_types(stage.get("targets", {}).get("terrain_weights", {})))
            groups.discard("plane")
            if groups:
                self.logger.writer.add_custom_scalars(success_layout(sorted(groups)))
        for it in range(start_it, total_it):
            if self.terrain_env_factory is not None and self._rebuild_terrain_scene(it):
                obs = self.env.get_observations().to(self.device)
            start = time.time()
            with torch.inference_mode():
                self._prepare_jump_normalizers()
                for _ in range(self.cfg["num_steps_per_env"]):
                    actions = self.alg.act(obs)
                    obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))
                    if self.cfg.get("check_for_nan", True):
                        check_nan(obs, rewards, dones)
                    obs, rewards, dones = (obs.to(self.device), rewards.to(self.device), dones.to(self.device))
                    self.alg.process_env_step(obs, rewards, dones, extras)
                    intrinsic_rewards = self.alg.intrinsic_rewards if self.cfg["algorithm"]["rnd_cfg"] else None
                    self.logger.process_env_step(rewards, dones, extras, intrinsic_rewards)
                stop = time.time()
                collect_time = stop - start
                start = stop
                self.alg.compute_returns(obs)
            loss_dict = self.alg.update()
            learn_time = time.time() - start
            self.current_learning_iteration = it
            self.logger.log(
                it=it, start_it=start_it, total_it=total_it, collect_time=collect_time, learn_time=learn_time,
                loss_dict=loss_dict, learning_rate=self.alg.learning_rate, action_std=self.alg.get_policy().output_std,
                rnd_weight=self.alg.rnd.weight if self.cfg["algorithm"]["rnd_cfg"] else None,
            )
            if self.logger.writer is not None and it % self.cfg["save_interval"] == 0:
                self.save(os.path.join(self.logger.log_dir, f"model_{it}.pt"))
        if self.logger.writer is not None:
            self.save(os.path.join(self.logger.log_dir, f"model_{self.current_learning_iteration}.pt"))
            self.logger.stop_logging_writer()

    def _configure_multi_gpu(self):
        workers = self.workers
        if workers is None or not workers.distributed:
            return super()._configure_multi_gpu()
        self.is_distributed = True
        self.gpu_global_rank, self.gpu_local_rank = workers.rank, workers.local_rank
        self.gpu_world_size = workers.world_size
        self.cfg["multi_gpu"] = dict(global_rank=workers.rank, local_rank=workers.local_rank, world_size=workers.world_size)

    def save(self, path, infos=None):
        infos = {**(infos or {}), "infantry_env": self._environment_state(),
                 "jump_normalizers_primed": self._jump_normalizers_primed}
        return super().save(path, infos)

    def load(self, path, load_cfg=None, strict=True, map_location=None, *, restore_reward_scales=True):
        # RSL-RL 在 rollout 的 inference_mode 中替换归一化缓存；重载前将其实体化为普通 Tensor。
        for model in (self.alg.actor, self.alg.critic):
            for module in model.modules():
                for name, buffer in module.named_buffers(recurse=False):
                    if buffer.is_inference():
                        setattr(module, name, buffer.clone())
        infos = super().load(path, load_cfg=load_cfg, strict=strict, map_location=map_location) or {}
        self._jump_normalizers_primed = bool(infos.get("jump_normalizers_primed", False))
        # 环境和 GRU 的运行时缓存也可能来自上一次 rollout；优化器加载仍在普通模式执行。
        with torch.inference_mode():
            if load_cfg is None or load_cfg.get("iteration", True):
                state = infos.get("infantry_env")
                if state is None:
                    raise ValueError("Checkpoint is missing infos.infantry_env. Use --load-weight with compatible weights to start a new run.")
                self._terrain_cross_state = deepcopy(state.get("terrain_cross", {})) if restore_reward_scales else {}
                self.env.load_training_state_dict(state, restore_reward_scales=restore_reward_scales)
            self.alg.actor.reset()
            self.alg.critic.reset()
        return infos
