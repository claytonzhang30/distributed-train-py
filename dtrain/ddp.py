"""DistributedDataParallel (DDP) training wrapper."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

logger = logging.getLogger(__name__)


@dataclass
class DDPConfig:
    """Configuration for DDP training."""

    backend: str = "nccl"
    find_unused_parameters: bool = False
    gradient_as_bucket_view: bool = True
    static_graph: bool = False


class DDPTrainer:
    """Wraps a model in DDP and provides a simple training loop."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module | None = None,
        config: DDPConfig | None = None,
        device: torch.device | None = None,
    ):
        self.config = config or DDPConfig()

        # ---- Distributed setup ----
        if not dist.is_initialized():
            dist.init_process_group(backend=self.config.backend)

        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))

        if device is None:
            device = torch.device(f"cuda:{self.local_rank}")
        self.device = device
        torch.cuda.set_device(self.device)

        # ---- Model ----
        model = model.to(self.device)
        self.model = DDP(
            model,
            device_ids=[self.local_rank],
            find_unused_parameters=self.config.find_unused_parameters,
            gradient_as_bucket_view=self.config.gradient_as_bucket_view,
            static_graph=self.config.static_graph,
        )
        self.optimizer = optimizer
        self.criterion = criterion

    # ------------------------------------------------------------------
    # DataLoader helper
    # ------------------------------------------------------------------
    def make_dataloader(
        self,
        dataset,
        batch_size: int = 32,
        num_workers: int = 4,
        pin_memory: bool = True,
        drop_last: bool = True,
        **kwargs,
    ) -> DataLoader:
        sampler = DistributedSampler(
            dataset, num_replicas=self.world_size, rank=self.rank, drop_last=drop_last
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Single training step
    # ------------------------------------------------------------------
    def train_step(self, batch: Any) -> dict[str, float]:
        self.model.train()
        inputs, targets = batch
        inputs = inputs.to(self.device, non_blocking=True)
        targets = targets.to(self.device, non_blocking=True)

        self.optimizer.zero_grad()
        outputs = self.model(inputs)

        if self.criterion is not None:
            loss = self.criterion(outputs, targets)
        else:
            loss = outputs  # model returns loss directly

        loss.backward()
        self.optimizer.step()

        return {"loss": loss.item()}

    # ------------------------------------------------------------------
    # Full epoch
    # ------------------------------------------------------------------
    def train_epoch(
        self,
        dataloader: DataLoader,
        log_interval: int = 100,
    ) -> dict[str, float]:
        if hasattr(dataloader, "sampler") and hasattr(dataloader.sampler, "set_epoch"):
            dataloader.sampler.set_epoch(0)  # caller should pass epoch

        total_loss = 0.0
        num_batches = 0

        for i, batch in enumerate(dataloader):
            metrics = self.train_step(batch)
            total_loss += metrics["loss"]
            num_batches += 1

            if self.rank == 0 and (i + 1) % log_interval == 0:
                logger.info("Step %d — loss: %.4f", i + 1, metrics["loss"])

        avg_loss = total_loss / max(num_batches, 1)
        return {"avg_loss": avg_loss}

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        for batch in dataloader:
            inputs, targets = batch
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            outputs = self.model(inputs)

            if self.criterion is not None:
                loss = self.criterion(outputs, targets)
                total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)

        # Aggregate across ranks
        t = torch.tensor([avg_loss], device=self.device)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        avg_loss = (t / self.world_size).item()

        return {"val_loss": avg_loss}

    # ------------------------------------------------------------------
    # Checkpoint
    # ------------------------------------------------------------------
    def save_checkpoint(self, path: str, **extra) -> None:
        if self.rank == 0:
            torch.save(
                {
                    "model": self.model.module.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    **extra,
                },
                path,
            )
            logger.info("Checkpoint saved → %s", path)

    def load_checkpoint(self, path: str) -> dict:
        ckpt = torch.load(path, map_location=self.device)
        self.model.module.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        logger.info("Checkpoint loaded ← %s", path)
        return ckpt

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------
    def destroy(self) -> None:
        dist.destroy_process_group()
