"""GRPO Actor worker with packed FA2 micro-batching, redundant old_log_prob skip, and zero-VRAM LoRA reference."""
from __future__ import annotations

import types
import torch
import torch.distributed as dist
from verl import DataProto
from verl.single_controller.base.decorator import Dispatch, make_nd_compute_dataproto_dispatch_fn, register
from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla, kl_penalty
from verl.utils.device import get_device_id
from verl.utils.fsdp_utils import fsdp_version, load_fsdp_model_to_gpu, offload_fsdp_model_to_cpu
from verl.workers.fsdp_workers import AsyncActorRolloutRefWorker

from ecom_rl.base_sft_grpo.grpo.memory import release_cpu_memory, signature


def global_token_scale(local_tokens: int, global_tokens: int, world_size: int) -> float:
    if global_tokens <= 0 or world_size < 1 or not 0 <= local_tokens <= global_tokens:
        raise ValueError("Invalid global gradient normalization")
    return local_tokens * world_size / global_tokens


def _iter_micro_batches(data: DataProto, sizes_key: str):
    sizes = data.meta_info.get(sizes_key)
    if sizes is None:
        return data.split(1)
    if sum(sizes) != len(data):
        raise ValueError(f"{sizes_key} sum {sum(sizes)} != local batch size {len(data)}")
    out = []
    pos = 0
    for sz in sizes:
        out.append(data.slice(pos, pos + sz))
        pos += sz
    return out


def update_once(self, data: DataProto) -> dict:
    """Single globally token-normalized GRPO Actor update across packed variable-length micro-batches."""
    if self.config.ppo_epochs != 1 or self.config.entropy_coeff != 0:
        raise ValueError("Outcome-GRPO requires ppo_epochs=1 and entropy_coeff=0")
    self.actor_module.train()
    world = dist.get_world_size() if dist.is_initialized() else 1
    global_tokens = int(data.meta_info["grpo_global_actor_tokens"])
    device = next(self.actor_module.parameters()).device
    count = data.batch["response_mask"].sum().to(device)
    if dist.is_initialized():
        dist.all_reduce(count)
    if int(count.item()) != global_tokens:
        raise ValueError("Dispatched token count differs from global denominator")
    temperature = float(data.meta_info["temperature"])
    metrics = dict(actor_pg_loss=0.0, actor_kl_loss=0.0, actor_clipfrac=0.0, actor_ppo_kl=0.0)
    self.actor_optimizer.zero_grad()
    for micro in _iter_micro_batches(data, "packed_micro_batch_sizes"):
        micro = micro.to(device)
        inputs = dict(micro.batch)
        mask = inputs["response_mask"]
        _, log_prob = self._forward_micro_batch(inputs, temperature=temperature, calculate_entropy=False)
        active = int(mask.sum().item())
        if active:
            old_lp = inputs["old_log_probs"] if "old_log_probs" in inputs else log_prob.detach()
            pg, info = compute_policy_loss_vanilla(
                old_lp, log_prob, inputs["advantages"], mask, loss_agg_mode="token-mean", config=self.config
            )
            kl = (
                kl_penalty(logprob=log_prob, ref_logprob=inputs["ref_log_prob"], kl_penalty=self.config.kl_loss_type)
                * mask
            ).sum() / active
            scale = global_token_scale(active, global_tokens, world)
            loss = (pg + self.config.kl_loss_coef * kl) * scale
            metrics["actor_pg_loss"] += pg.detach().item() * scale
            metrics["actor_kl_loss"] += kl.detach().item() * scale
            metrics["actor_clipfrac"] += info["actor/pg_clipfrac"] * scale
            metrics["actor_ppo_kl"] += info["actor/ppo_kl"] * scale
        else:
            loss = log_prob.sum() * 0.0
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite Actor loss")
        if self.scaler is None:
            loss.backward()
        else:
            self.scaler.scale(loss).backward()
    norm = self._optimizer_step()
    if not torch.isfinite(norm):
        raise ValueError("Nonfinite Actor gradient norm")
    self.actor_optimizer.zero_grad()
    return {
        "actor/pg_loss": [metrics["actor_pg_loss"]],
        "actor/kl_loss": [metrics["actor_kl_loss"]],
        "actor/pg_clipfrac": [metrics["actor_clipfrac"]],
        "actor/ppo_kl": [metrics["actor_ppo_kl"]],
        "actor/grad_norm": [norm.detach().item()],
        "actor/optimizer_steps": [1.0],
    }


class CheckpointMemoryMixin:
    def _memory_checkpoint_manager(self):
        from ecom_rl.base_sft_grpo.grpo.checkpoint import MemoryFSDPCheckpointManager

        old = self.checkpoint_manager
        if isinstance(old, MemoryFSDPCheckpointManager):
            return
        manager = MemoryFSDPCheckpointManager(
            model=old.model,
            optimizer=old.optimizer,
            lr_scheduler=old.lr_scheduler,
            processing_class=old.processing_class,
            checkpoint_config=old.checkpoint_config,
        )
        manager.previous_saved_paths = list(old.previous_saved_paths)
        manager.previous_global_step = old.previous_global_step
        self.checkpoint_manager = manager

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        self._memory_checkpoint_manager()
        return super().save_checkpoint(local_path, hdfs_path, global_step, max_ckpt_to_keep)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=False):
        self._memory_checkpoint_manager()
        return super().load_checkpoint(local_path, hdfs_path, del_local_after_load)


class ProbedActor(CheckpointMemoryMixin, AsyncActorRolloutRefWorker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        result = super().init_model()
        if self._is_actor and getattr(self, "_response_logits_only", False):
            from ecom_rl.base_sft_grpo.grpo.response_logits import ResponseOnlyPPOActor

            previous = self.actor
            self.actor = ResponseOnlyPPOActor(previous.config, previous.actor_module, previous.actor_optimizer)
        return result

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def parameter_signature(self):
        module = self.actor_module_fsdp if self._is_actor else self.ref_module_fsdp
        value = signature(module)
        release_cpu_memory()
        return value


class GRPOActor(ProbedActor):
    _response_logits_only = True

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def frozen_parameter_signature(self):
        value = signature(self.actor_module_fsdp, frozen_only=True)
        release_cpu_memory()
        return value

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def restore_verified(self, actor_path):
        from ecom_rl.base_sft_grpo.grpo.resume import verify_worker_restore

        self.load_checkpoint(actor_path, del_local_after_load=False)
        return verify_worker_restore(self, actor_path)

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    def compute_ref_log_prob(self, data: DataProto):
        if not self._is_lora:
            return super().compute_ref_log_prob(data)
        assert self._is_actor
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)
        temperature = self.config.rollout.temperature
        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        sub = data.select(batch_keys=select_keys)
        sub.meta_info.update(data.meta_info)
        self.actor.actor_module.eval()
        log_probs_lst = []
        with self.ulysses_sharding_manager:
            with self.actor.actor_module.disable_adapter(), torch.no_grad():
                for micro in _iter_micro_batches(sub, "packed_ref_micro_batch_sizes"):
                    micro = micro.to(get_device_id())
                    _, lp = self.actor._forward_micro_batch(
                        dict(micro.batch), temperature=temperature, calculate_entropy=False
                    )
                    log_probs_lst.append(lp)
            output = DataProto.from_dict(tensors={"ref_log_prob": torch.concat(log_probs_lst, dim=0)})
        output = output.to("cpu")
        if self.world_size > 1 and fsdp_version(self.actor.actor_module) == 1:
            self.actor.actor_module._handle.reshard(True)
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)
        return output

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        result = super().init_model()
        if self._is_actor:
            if self._is_lora:
                trainable = [
                    name for name, parameter in self.actor_module_fsdp.named_parameters() if parameter.requires_grad
                ]
                if not trainable or any(".lora_" not in name for name in trainable):
                    raise ValueError("The LoRA Actor must expose only trainable adapter parameters")
            self.actor.update_policy = types.MethodType(update_once, self.actor)
        return result
