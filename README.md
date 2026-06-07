# distributed-train-py

Distributed training utilities for PyTorch — DDP, FSDP, pipeline parallelism, gradient accumulation, and mixed precision.

## Modules

| Module | Description |
|--------|-------------|
| `dtrain.ddp` | DDP wrapper with training loop, checkpointing, evaluation |
| `dtrain.fsdp` | FSDP wrapper with auto-wrap policies and mixed precision |
| `dtrain.pipeline` | Pipeline parallelism (manual microbatch + pipelining API) |
| `dtrain.utils` | Gradient accumulation, mixed-precision scaler, distributed helpers |

## Install

```bash
pip install -e .
```

## Quick Start

```python
from dtrain import DDPTrainer, DDPConfig, GradAccumulator, MixedPrecisionScaler

model = MyModel()
optimizer = torch.optim.AdamW(model.parameters())
criterion = nn.CrossEntropyLoss()

trainer = DDPTrainer(model, optimizer, criterion, config=DDPConfig())
loader = trainer.make_dataloader(dataset, batch_size=32)

for epoch in range(10):
    metrics = trainer.train_epoch(loader)
    val = trainer.evaluate(val_loader)
    trainer.save_checkpoint(f"ckpt_{epoch}.pt")
```

## MNIST Example

```bash
torchrun --nproc_per_node=4 examples/mnist_ddp.py
```

## Key Features

- **Gradient accumulation** — train with effective batch sizes larger than GPU memory
- **Mixed precision** — AMP with automatic loss scaling (bf16/fp16)
- **FSDP** — sharded training for models that don't fit on one GPU
- **Pipeline parallelism** — split model layers across devices
- **Checkpoint management** — save/load with proper DDP/FSDP handling

## License

MIT

<!-- history: 2026-06-07 -->
