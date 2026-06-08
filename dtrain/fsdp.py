"""Fully Sharded Data Parallel (FSDP) training wrapper."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
)
from torch.distributed.fsdp.wrap import (
    size_based_auto_wrap_policy,
    transformer_auto_wrap_policy,
)
from torch.utils.data import DataLoader, DistributedSampler

logger = logging.getLogger(__name__)


@dataclass
class FSDPConfig:
    """Configuration for FSDP training."""

    sharding_strategy: ShardingStrategy = ShardingStrategy.FULL_SHARD
    mixed_precision_dtype: torch.dtype = torch.bfloat16
    auto_wrap_min_params: int = 1_000_000
    transformer_layer_cls: type | None = None
    backward_prefetch: str = "BACKWARD_PRE"
    cpu_offload: bool = False


class FSDPTrainer:
    """Wraps a model in FSDP and provides a training loop."""

    def __init__(
        self,
        model: nn.Module,
        optimizer_class: type = torch.optim.AdamW,
        optimizer_kwargs: dict | None = None,
        criterion: nn.Module | None = None,
        config: FSDPConfig | None = None,
    ):
        self.config = config or FSDPConfig()

        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")

        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))

        self.device = torch.device(f"cuda:{self.local_rank}")
        torch.cuda.set_device(self.device)

        # ---- Mixed precision ----
        mp = MixedPrecision(
            param_dtype=self.config.mixed_precision_dtype,
            reduce_dtype=self.config.mixed_precision_dtype,
            buffer_dtype=self.config.mixed_precision_dtype,
        )

        # ---- Auto-wrap policy ----
        if self.config.transformer_layer_cls is not None:
            wrap_policy = transformer_auto_wrap_policy(
                transformer_layer_cls={self.config.transformer_layer_cls}
            )
        else:
            wrap_policy = size_based_auto_wrap_policy(
                min_num_params=self.config.auto_wrap_min_params
            )

        # ---- Wrap ----
        self.model = FSDP(
            model,
            auto_wrap_policy=wrap_policy,
            mixed_precision=mp,
            sharding_strategy=self.config.sharding_strategy,
            device_id=self.local_rank,
            cpu_offload=(
                __import__("torch.distributed.fsdp", fromlist=["CPUOffload"]).CPUOffload()
                if self.config.cpu_offload
                else None
            ),
        )

        self.optimizer = (optimizer_kwargs or {}).pop("_class", optimizer_class)(
            self.model.parameters(), **(optimizer_kwargs or {})
        )
        self.criterion = criterion

    # ------------------------------------------------------------------
    def make_dataloader(self, dataset, batch_size: int = 32, num_workers: int = 4, **kw) -> DataLoader:
        sampler = DistributedSampler(dataset, num_replicas=self.world_size, rank=self.rank)
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                          num_workers=num_workers, pin_memory=True, **kw)

    # ------------------------------------------------------------------
    def train_step(self, batch: Any) -> dict[str, float]:
        self.model.train()
        inputs, targets = batch
        inputs = inputs.to(self.device, non_blocking=True)
        targets = targets.to(self.device, non_blocking=True)

        self.optimizer.zero_grad()
        outputs = self.model(inputs)
        loss = self.criterion(outputs, targets) if self.criterion else outputs
        loss.backward()
        self.model.clip_grad_norm_(1.0)
        self.optimizer.step()

        return {"loss": loss.item()}

    # ------------------------------------------------------------------
    def save_checkpoint(self, path: str) -> None:
        """Save full state (FSDP consolidates shards automatically)."""
        from torch.distributed.fsdp import FullStateDictConfig, StateDictType

        cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(self.model, StateDictType.FULL_STATE_DICT, cfg):
            sd = self.model.state_dict()

        if self.rank == 0:
            torch.save(sd, path)
            logger.info("FSDP checkpoint saved → %s", path)

    def load_checkpoint(self, path: str) -> None:
        from torch.distributed.fsdp import FullStateDictConfig, StateDictType

        sd = torch.load(path, map_location="cpu")
        cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(self.model, StateDictType.FULL_STATE_DICT, cfg):
            self.model.load_state_dict(sd)
        logger.info("FSDP checkpoint loaded ← %s", path)
