"""Shared utilities — gradient accumulation and mixed-precision helpers."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Gradient accumulation
# ---------------------------------------------------------------------------
class GradAccumulator:
    """Accumulate gradients over multiple microbatches before stepping.

    Usage::

        accum = GradAccumulator(optimizer, model, accumulation_steps=4)
        for batch in dataloader:
            loss = model(batch)
            accum.backward(loss)
            if accum.step():
                # optimizer stepped — log loss, etc.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        model: nn.Module,
        accumulation_steps: int = 1,
        max_grad_norm: float | None = 1.0,
    ):
        self.optimizer = optimizer
        self.model = model
        self.accumulation_steps = max(1, accumulation_steps)
        self.max_grad_norm = max_grad_norm

        self._step_count = 0
        self._micro_step = 0
        self._total_loss = 0.0

    @property
    def step_count(self) -> int:
        return self._step_count

    def zero_grad(self) -> None:
        self.optimizer.zero_grad()
        self._micro_step = 0
        self._total_loss = 0.0

    def backward(self, loss: torch.Tensor) -> None:
        """Backward pass with gradient scaling for accumulation."""
        scaled = loss / self.accumulation_steps
        scaled.backward()
        self._total_loss += loss.item()
        self._micro_step += 1

    def step(self) -> bool:
        """Call after backward. Returns True if the optimizer actually stepped."""
        if self._micro_step < self.accumulation_steps:
            return False

        # Gradient clipping
        if self.max_grad_norm is not None:
            nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

        self.optimizer.step()
        self.optimizer.zero_grad()

        self._step_count += 1
        avg_loss = self._total_loss / self.accumulation_steps
        self._micro_step = 0
        self._total_loss = 0.0

        return True

    def avg_loss(self) -> float:
        if self._micro_step == 0:
            return 0.0
        return self._total_loss / self._micro_step


# ---------------------------------------------------------------------------
# Mixed-precision scaler
# ---------------------------------------------------------------------------
@dataclass
class MixedPrecisionConfig:
    """Configuration for AMP training."""

    enabled: bool = True
    dtype: torch.dtype = torch.bfloat16
    init_scale: float = 2.0**16
    growth_interval: int = 2000
    growth_factor: float = 2.0
    backoff_factor: float = 0.5


class MixedPrecisionScaler:
    """Manages AMP autocast + GradScaler for mixed-precision training.

    Usage::

        mp = MixedPrecisionScaler()
        for batch in dataloader:
            with mp.autocast():
                loss = model(batch)
            mp.backward(loss)
            mp.step(optimizer)
    """

    def __init__(self, config: MixedPrecisionConfig | None = None):
        self.config = config or MixedPrecisionConfig()
        self.scaler = GradScaler(
            init_scale=self.config.init_scale,
            growth_interval=self.config.growth_interval,
            growth_factor=self.config.growth_factor,
            backoff_factor=self.config.backoff_factor,
            enabled=self.config.enabled,
        )

    def autocast(self):
        """Context manager for mixed-precision forward pass."""
        return autocast(
            dtype=self.config.dtype,
            enabled=self.config.enabled,
        )

    def backward(self, loss: torch.Tensor) -> None:
        """Scaled backward pass."""
        self.scaler.scale(loss).backward()

    def step(self, optimizer: torch.optim.Optimizer) -> None:
        """Scaled optimizer step."""
        self.scaler.step(optimizer)
        self.scaler.update()

    def unscale_(self, optimizer: torch.optim.Optimizer) -> None:
        """Manually unscale gradients (for clipping, etc.)."""
        self.scaler.unscale_(optimizer)

    @property
    def scale(self) -> float:
        return self.scaler.get_scale()


# ---------------------------------------------------------------------------
# Distributed communication helpers
# ---------------------------------------------------------------------------
def all_reduce_mean(tensor: torch.Tensor, world_size: int) -> torch.Tensor:
    """All-reduce and average a tensor across ranks."""
    import torch.distributed as dist

    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    tensor /= world_size
    return tensor


def reduce_loss_dict(
    loss_dict: dict[str, float], device: torch.device, world_size: int
) -> dict[str, float]:
    """All-reduce a dict of loss values and return averages."""
    import torch.distributed as dist

    keys = sorted(loss_dict.keys())
    values = torch.tensor([loss_dict[k] for k in keys], device=device)
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    values /= world_size
    return {k: v.item() for k, v in zip(keys, values)}
