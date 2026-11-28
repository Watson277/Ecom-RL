# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import logging
import os
import warnings
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from dataclasses import asdict, dataclass
from typing import Optional

import torch
import torch.distributed
from accelerate import init_empty_weights
from omegaconf import DictConfig
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardedOptimStateDictConfig, ShardedStateDictConfig, StateDictType
from transformers import GenerationConfig, PreTrainedTokenizer, ProcessorMixin
from transformers.dynamic_module_utils import custom_object_save

from verl.utils.device import is_cuda_available
from verl.utils.fs import copy_to_local, is_non_local, local_mkdir_safe
from verl.utils.fsdp_utils import fsdp_version, get_fsdp_full_state_dict, get_fsdp_state_ctx
from verl.utils.logger import log_with_rank

from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager, FSDPConfig
from ecom_rl.base_sft_grpo.grpo.memory import release_cpu_memory
from ecom_rl.base_sft_grpo.grpo.checkpoint_resources import (policy, checkpoint_slot, durable_save,
    event, host_sample, storage_inventory, compact_sharded_storage, wait_for_resources)

# Setup logging
logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))



# Adapted from pinned verl d62da4950573d7a4b7ef2362337952e7ab59e78d.
# Keep checkpoint format, FSDP collective order, RNG/scheduler and retention logic.
# Add serialized durable writes and GPU-side sharded state preparation, retaining
# the pinned torch ZIP model/optimizer/RNG format and CPU-backed mmap reader.
def read_state(path):
    return torch.load(path, weights_only=False, map_location='cpu', mmap=True)


class MemoryFSDPCheckpointManager(FSDPCheckpointManager):
    # The legacy path remains available only to bounded comparison probes.
    low_cpu_save = True

    def _on_rank(self, rank, operation):
        """CPU rendezvous: no outstanding NCCL watchdog while disk I/O waits."""
        outcome = [None]
        if self.rank == rank:
            try:
                operation()
                outcome[0] = {'ok': True}
            except Exception as exc:
                outcome[0] = {'ok': False, 'error': type(exc).__name__ + ': ' + str(exc)}
        torch.distributed.broadcast_object_list(outcome, src=rank, group=self._checkpoint_io_group)
        if not outcome[0]['ok']:
            raise RuntimeError('Checkpoint rank ' + str(rank) + ': ' + outcome[0]['error'])

    @contextmanager
    def _save_slot(self, local_path):
        if not self.low_cpu_save:
            yield
            return
        if fsdp_version(self.model) != 1 or self.should_save_hf_model:
            raise ValueError('Low CPU save requires FSDP1 sharded state without full HF export')
        self._save_policy = policy()
        if not hasattr(self, '_checkpoint_io_group'):
            self._checkpoint_io_group = torch.distributed.new_group(
                backend='gloo', timeout=timedelta(seconds=1200))
        self._save_journal = Path(local_path) / f'resource_rank_{self.rank}.jsonl'
        slot = checkpoint_slot(self._save_policy, local_path, self._save_journal)
        entered = False
        def acquire():
            nonlocal entered
            slot.__enter__()
            entered = True
        try:
            self._on_rank(0, acquire)
            # Sharded GPU state adds one local model-shard copy, plus FSDP's
            # transient layer gather. Check headroom before collective preparation.
            def gpu_headroom():
                if not torch.cuda.is_available():
                    return
                torch.cuda.empty_cache()
                free, _ = torch.cuda.mem_get_info()
                local_bytes = sum(p.numel() * p.element_size() for p in self.model.parameters())
                required = int(local_bytes * 1.25 + self._save_policy['gpu_reserve_gib'] * 1024**3)
                event(self._save_journal, 'GPU_HEADROOM', free_bytes=free, required_bytes=required)
                if free < required:
                    raise RuntimeError('Insufficient GPU headroom for GPU-side sharded checkpoint state')
            for rank in range(self.world_size):
                self._on_rank(rank, gpu_headroom)
            yield
        finally:
            if self.rank == 0 and entered:
                slot.__exit__(None, None, None)

    def _write_state(self, state, path):
        if not self.low_cpu_save:
            torch.save(state, path)
            return
        inventory = storage_inventory(state)
        process_memory = lambda: {line.split(':')[0]: int(line.split()[1]) for line in
            Path('/proc/self/status').read_text().splitlines() if line.startswith(('VmRSS:', 'VmHWM:'))}
        event(self._save_journal, 'STATE_PREPARED', path=str(path), inventory=inventory,
              process_memory_kib=process_memory())
        def write():
            if inventory['largest_gpu_storage_bytes'] > self._save_policy['max_gpu_storage_gib'] * 1024**3:
                raise ValueError('Single GPU storage exceeds bounded CPU staging policy')
            settings = dict(self._save_policy, stable_samples=1)
            wait_for_resources(settings, Path(path).parent, self._save_journal)
            event(self._save_journal, 'WRITE_STARTED', path=str(path), inventory=inventory,
                  host=host_sample(),process_memory_kib=process_memory())
            durable_save(state, path, ioprio=settings['writer_ioprio'])
            event(self._save_journal, 'WRITE_COMPLETE', path=str(path), inventory=inventory,
                  host=host_sample(),process_memory_kib=process_memory())
        for rank in range(self.world_size):
            self._on_rank(rank, write)

    def load_checkpoint(self, local_path: str, hdfs_path: str = None, del_local_after_load=False):
        """
        Load an FSDP checkpoint for this rank.

        Downloads and loads:
          - model and optimizer shards
          - extra state dict (scheduler + RNG)

        Args:
            local_path: Directory with per-rank checkpoint files.
            hdfs_path: Unused (for API compatibility).
            del_local_after_load: Remove local files after loading.
        """
        if local_path is None:
            return

        # check if the checkpoint_load_contents is valid
        if self.should_load_model:
            assert self.model is not None, "model must be provided when checkpoint_contents.load includes ['model']"
        if self.should_load_optimizer:
            assert self.optimizer is not None, (
                "optimizer must be provided when checkpoint_contents.load includes ['optimizer']"
            )

        # every rank download its own checkpoint
        state_dict_cfg = (
            ShardedStateDictConfig(offload_to_cpu=True if is_cuda_available else False)
            if self.should_load_model
            else None
        )
        optim_cfg = (
            ShardedOptimStateDictConfig(offload_to_cpu=True if is_cuda_available else False)
            if self.should_load_optimizer
            else None
        )
        with get_fsdp_state_ctx(self.model, StateDictType.SHARDED_STATE_DICT, state_dict_cfg, optim_cfg):
            if self.should_load_model:
                remote_model_path = os.path.join(local_path, f"model_world_size_{self.world_size}_rank_{self.rank}.pt")
                local_model_path = copy_to_local(remote_model_path)
                model_state_dict = read_state(local_model_path)
                self.model.load_state_dict(model_state_dict)
                del model_state_dict
                release_cpu_memory()
                log_with_rank(f"Loaded model from {remote_model_path}", rank=self.rank, logger=logger)

            if self.should_load_optimizer:
                remote_optim_path = os.path.join(local_path, f"optim_world_size_{self.world_size}_rank_{self.rank}.pt")
                local_optim_path = copy_to_local(remote_optim_path)
                optimizer_state_dict = read_state(local_optim_path)
                self.optimizer.load_state_dict(optimizer_state_dict)
                del optimizer_state_dict
                release_cpu_memory()
                log_with_rank(f"Loaded optimizer from {remote_optim_path}", rank=self.rank, logger=logger)

        if self.should_load_extra:
            remote_extra_state_path = os.path.join(
                local_path, f"extra_state_world_size_{self.world_size}_rank_{self.rank}.pt"
            )
            local_extra_state_path = copy_to_local(remote_extra_state_path)
            extra_state_dict = read_state(local_extra_state_path)
            # recover random state
            if "rng" in extra_state_dict:
                # 'rng' may not exist for backward compatibility
                self.load_rng_state(extra_state_dict["rng"])
                log_with_rank(f"Loaded rng from {remote_extra_state_path}", rank=self.rank, logger=logger)

            lr_scheduler_state_dict = extra_state_dict["lr_scheduler"]
            if lr_scheduler_state_dict is not None and self.lr_scheduler is not None:
                self.lr_scheduler.load_state_dict(lr_scheduler_state_dict)
                log_with_rank(f"Loaded lr_scheduler from {remote_extra_state_path}", rank=self.rank, logger=logger)

        if self.rank == 0 and del_local_after_load:
            try:
                os.remove(local_model_path) if is_non_local(local_model_path) else None
                os.remove(local_optim_path) if is_non_local(local_optim_path) else None
                os.remove(local_extra_state_path) if is_non_local(local_extra_state_path) else None
            except Exception as e:
                log_with_rank(
                    f"remove local resume ckpt file after loading failed, exception {e} will be ignored",
                    rank=self.rank,
                    logger=logger,
                )

        # wait for everyone to load checkpoints
        torch.distributed.barrier()

    def save_checkpoint(self, local_path: str, hdfs_path: str = None, global_step: int = 0, max_ckpt_to_keep=None):
        """
        Save an FSDP checkpoint for this rank.

        Writes:
          - model & optimizer shard files
          - extra state dict (scheduler + RNG)
          - HF tokenizer/processor and model/config on rank 0
          - optional full HF model under 'huggingface/' if requested

        Rotates old checkpoints, keeping at most `max_ckpt_to_keep`.

        Args:
            local_path: Target directory for checkpoint files.
            hdfs_path: Unused (for API compatibility).
            global_step: Current training step (used for bookkeeping).
            max_ckpt_to_keep: Number of recent checkpoints to retain.
        """
        if local_path is None:
            return

        # record the previous global step
        self.previous_global_step = global_step

        local_path = local_mkdir_safe(local_path)
        torch.distributed.barrier()

        # check if the checkpoint_save_contents is valid
        if self.should_save_model:
            assert self.model is not None, "model must be provided when checkpoint_contents.save includes ['model']"
        if self.should_save_optimizer:
            assert self.optimizer is not None, (
                "optimizer must be provided when checkpoint_contents.save includes ['optimizer']"
            )

        # every rank will save its own model and optim shard
        # Keep the prepared model shards on GPU. Native torch.save stages one
        # storage to CPU at a time; only one rank writes, rather than eagerly
        # retaining every rank's full CPU state dictionary at once.
        state_dict_cfg = ShardedStateDictConfig(offload_to_cpu=not self.low_cpu_save)
        optim_cfg = ShardedOptimStateDictConfig(offload_to_cpu=True if is_cuda_available else False)
        with self._save_slot(local_path), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with get_fsdp_state_ctx(self.model, StateDictType.SHARDED_STATE_DICT, state_dict_cfg, optim_cfg):
                model_path = os.path.join(local_path, f"model_world_size_{self.world_size}_rank_{self.rank}.pt")
                optim_path = os.path.join(local_path, f"optim_world_size_{self.world_size}_rank_{self.rank}.pt")
                extra_path = os.path.join(local_path, f"extra_state_world_size_{self.world_size}_rank_{self.rank}.pt")

                if self.should_save_model:
                    model_state_dict = self.model.state_dict()
                    if self.low_cpu_save:
                        before = storage_inventory(model_state_dict)
                        model_state_dict, packed = compact_sharded_storage(model_state_dict)
                        event(self._save_journal, 'LOCAL_SHARDS_COMPACTED', before=before,
                              after=storage_inventory(model_state_dict), **packed)
                    self._write_state(model_state_dict, model_path)
                    del model_state_dict
                    release_cpu_memory()
                    log_with_rank(f"Saved model to {os.path.abspath(model_path)}", rank=self.rank, logger=logger)

                if self.should_save_optimizer:
                    optimizer_state_dict = self.optimizer.state_dict()
                    self._write_state(optimizer_state_dict, optim_path)
                    del optimizer_state_dict
                    release_cpu_memory()
                    log_with_rank(f"Saved optim to {os.path.abspath(optim_path)}", rank=self.rank, logger=logger)

                if self.should_save_extra:
                    lr_scheduler_state_dict = self.lr_scheduler.state_dict() if self.lr_scheduler is not None else None
                    extra_state_dict = {
                        "lr_scheduler": lr_scheduler_state_dict,
                        "rng": self.get_rng_state(),
                    }
                    self._write_state(extra_state_dict, extra_path)
                    log_with_rank(f"Saved extra_state to {os.path.abspath(extra_path)}", rank=self.rank, logger=logger)

        if self.rank == 0:
            # Save HF tokenizer/processor and model config on rank 0 to huggingface/ directory, no matter whether
            # huggingface model is requested to be saved or not.

            if fsdp_version(self.model) == 1:
                unwrap_model = self.model._fsdp_wrapped_module
            else:
                unwrap_model = self.model

            hf_config_tokenizer_path = os.path.join(local_path, "huggingface")
            local_mkdir_safe(hf_config_tokenizer_path)
            model_config = unwrap_model.config
            generation_config = None
            if unwrap_model.can_generate() and hasattr(model_config, "name_or_path") and model_config.name_or_path:
                try:
                    # Some model's name_or_path is empty if not initialized from pretrained,
                    # in this cases, we don't save generation config.
                    generation_config = GenerationConfig.from_pretrained(model_config.name_or_path)
                    generation_config.save_pretrained(hf_config_tokenizer_path)
                except Exception:
                    # if the generation config isn't available, we don't save it
                    pass

            model_config.save_pretrained(hf_config_tokenizer_path)
            if self.processing_class is not None:
                self.processing_class.save_pretrained(hf_config_tokenizer_path)
            log_with_rank(
                f"Saved model config and tokenizer class to {os.path.abspath(hf_config_tokenizer_path)}",
                rank=self.rank,
                logger=logger,
                log_only_rank_0=True,
            )

            # If we have a custom model, we copy the file defining it in the folder and set the attributes so it can be
            # loaded from the Hub.
            if hasattr(model_config, "auto_map"):
                custom_object_save(unwrap_model, hf_config_tokenizer_path, config=model_config)

            # Also save runtime FSDP config
            fsdp_config_path = os.path.join(local_path, "fsdp_config.json")
            fsdp_config = FSDPConfig(
                FSDP_version=fsdp_version(self.model),
                world_size=self.world_size,
            )
            with open(fsdp_config_path, "w") as f:
                json.dump(asdict(fsdp_config), f, indent=4)

        # wait for everyone to dump to local
        torch.distributed.barrier()

        if self.should_save_hf_model:
            # Only rank 0 will save hf model and,
            # offload to cpu to save LLMs which may be too large to fit in one GPU
            state_dict = get_fsdp_full_state_dict(self.model, offload_to_cpu=True, rank0_only=True)

            if self.rank == 0:
                hf_local_path = os.path.join(local_path, "huggingface")
                os.makedirs(hf_local_path, exist_ok=True)

                if "ForTokenClassification" in model_config.architectures[0]:
                    from transformers import AutoModelForTokenClassification

                    auto_model_cls = AutoModelForTokenClassification
                elif "ForCausalLM" in model_config.architectures[0]:
                    from transformers import AutoModelForCausalLM

                    auto_model_cls = AutoModelForCausalLM
                elif "ForConditionalGeneration" in model_config.architectures[0]:
                    # Handle different transformers versions for Vision2Seq models
                    import transformers
                    from packaging import version

                    if version.parse(transformers.__version__) >= version.parse("4.54.0"):
                        # transformers >= 4.54.0 uses AutoModelForImageTextToText
                        from transformers import AutoModelForImageTextToText

                        auto_model_cls = AutoModelForImageTextToText
                    else:
                        # transformers < 4.54.0 uses AutoModelForVision2Seq
                        from transformers import AutoModelForVision2Seq

                        auto_model_cls = AutoModelForVision2Seq
                else:
                    raise NotImplementedError(f"Unknown architecture {model_config['architectures']}")

                with init_empty_weights():
                    save_model = auto_model_cls.from_config(model_config, torch_dtype=torch.bfloat16)
                save_model.to_empty(device="cpu")

                if save_model.can_generate():
                    if generation_config is not None:
                        save_model.generation_config = generation_config
                    else:
                        print(
                            f"Warning: {self.__class__.__name__}.save_checkpoint: Generation config file not found "
                            f"in, using a generation config created from the model config when saving hf_model."
                        )

                save_model.save_pretrained(hf_local_path, state_dict=state_dict)
                log_with_rank(
                    f"Saved hf_model to {os.path.abspath(hf_local_path)}",
                    rank=self.rank,
                    logger=logger,
                    log_only_rank_0=True,
                )
                del state_dict
                del save_model

            # wait for rank0 to dump hf_model to local
            torch.distributed.barrier()

        # Retain the old role checkpoint until the new role save has returned.
        if (self.rank == 0 and isinstance(max_ckpt_to_keep, int)
                and max_ckpt_to_keep > 0 and len(self.previous_saved_paths) >= max_ckpt_to_keep):
            keep_start = len(self.previous_saved_paths) - max_ckpt_to_keep + 1
            self.remove_previous_save_local_path(self.previous_saved_paths[:keep_start])
            self.previous_saved_paths = self.previous_saved_paths[keep_start:]
        self.previous_saved_paths.append(local_path)
