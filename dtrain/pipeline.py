"""Pipeline parallelism helper using torch.distributed.pipelining."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Configuration for pipeline parallelism."""

    num_microbatches: int = 4
    chunks: int = 1  # gradient accumulation microbatches per step
    schedule: str = "1F1B"  # "1F1B" or "GPipe"
    loss_fn: nn.Module | None = None


class PipelineParallel:
    """Simple pipeline-parallel wrapper using torch.distributed.pipelining.

    Splits a model into stages across ranks.  Requires the model to be
    defined as a sequence of nn.Modules (one per stage).

    Example::

        stages = [EmbeddingLayer(), TransformerBlocks(), LMHead()]
        pipe = PipelineParallel(stages, config)
        loss = pipe.step(batch)
    """

    def __init__(
        self,
        stages: Sequence[nn.Module],
        config: PipelineConfig | None = None,
        device: torch.device | None = None,
    ):
        self.config = config or PipelineConfig()

        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")

        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()

        if device is None:
            device = torch.device(f"cuda:{self.rank}")
        self.device = device

        if len(stages) != self.world_size:
            raise ValueError(
                f"Expected {self.world_size} stages (one per rank), got {len(stages)}"
            )

        # Place this rank's stage on its device
        self.stage = stages[self.rank].to(self.device)
        self.optimizer = torch.optim.AdamW(self.stage.parameters())

    # ------------------------------------------------------------------
    def step(self, batch: Any) -> dict[str, float]:
        """Run one pipeline step using the pipelining API.

        Falls back to a simple sequential microbatch loop if
        ``torch.distributed.pipelining`` is not available.
        """
        try:
            return self._step_pipelining(batch)
        except ImportError:
            return self._step_manual(batch)

    # ------------------------------------------------------------------
    def _step_manual(self, batch: Any) -> dict[str, float]:
        """Manual microbatch pipeline (no pipelining lib needed).

        This is a simplified sequential pipeline for educational purposes.
        Proper pipeline parallelism overlaps communication; this version
        runs microbatches sequentially and syncs between stages.
        """
        inputs, targets = batch
        inputs = inputs.to(self.device, non_blocking=True)
        targets = targets.to(self.device, non_blocking=True)

        micro_size = inputs.shape[0] // self.config.num_microbatches
        total_loss = 0.0

        self.optimizer.zero_grad()

        for mb in range(self.config.num_microbatches):
            start = mb * micro_size
            end = start + micro_size
            micro_in = inputs[start:end]
            micro_tgt = targets[start:end]

            # Forward pass through this stage
            self.stage.train()
            out = self.stage(micro_in)

            if self.config.loss_fn is not None and self.rank == self.world_size - 1:
                loss = self.config.loss_fn(out, micro_tgt) / self.config.num_microbatches
                loss.backward()
                total_loss += loss.item() * self.config.num_microbatches
            else:
                # Intermediate stages: just backprop through the output
                out.sum().backward()

        self.optimizer.step()
        return {"loss": total_loss}

    # ------------------------------------------------------------------
    def _step_pipelining(self, batch: Any) -> dict[str, float]:
        """Use torch.distributed.pipelining for proper schedule."""
        from torch.distributed.pipelining import (
            SplitPoint,
            pipeline,
            Schedule1F1B,
            ScheduleGPipe,
        )

        inputs, targets = batch
        inputs = inputs.to(self.device, non_blocking=True)
        targets = targets.to(self.device, non_blocking=True)

        # Build pipeline from this stage
        pipe = pipeline(
            module=self.stage,
            mb_args=(inputs,),
            split_spec={},
        )

        if self.config.schedule == "GPipe":
            schedule = ScheduleGPipe(
                pipe, self.config.num_microbatches, loss_fn=self.config.loss_fn
            )
        else:
            schedule = Schedule1F1B(
                pipe, self.config.num_microbatches, loss_fn=self.config.loss_fn
            )

        if self.rank == 0:
            schedule.step(inputs)
            return {"loss": 0.0}
        elif self.rank == self.world_size - 1:
            losses = []
            schedule.step(target=targets, losses=losses)
            return {"loss": sum(losses) / len(losses) if losses else 0.0}
        else:
            schedule.step()
            return {"loss": 0.0}
