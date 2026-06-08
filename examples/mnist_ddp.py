"""MNIST training with DDP — minimal working example.

Launch with:
    torchrun --nproc_per_node=4 examples/mnist_ddp.py
"""

from __future__ import annotations

import logging
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

from dtrain import DDPTrainer, DDPConfig, GradAccumulator, MixedPrecisionScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Simple CNN
# ---------------------------------------------------------------------------
class MNISTNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        return self.fc2(x)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    # ---- Data ----
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    data_dir = os.environ.get("DATA_DIR", "./data")
    train_dataset = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(data_dir, train=False, transform=transform)

    # ---- Model & trainer ----
    model = MNISTNet()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    config = DDPConfig(backend="nccl")
    trainer = DDPTrainer(model, optimizer, criterion, config=config)

    train_loader = trainer.make_dataloader(train_dataset, batch_size=64)
    test_loader = trainer.make_dataloader(test_dataset, batch_size=256, drop_last=False)

    # ---- Optional: gradient accumulation + mixed precision ----
    accum = GradAccumulator(optimizer, trainer.model, accumulation_steps=4, max_grad_norm=1.0)
    mp = MixedPrecisionScaler()

    # ---- Train ----
    epochs = 5
    for epoch in range(1, epochs + 1):
        # Update sampler epoch for proper shuffling
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)

        total_loss = 0.0
        num_batches = 0

        for batch in train_loader:
            inputs, targets = batch
            inputs = inputs.to(trainer.device, non_blocking=True)
            targets = targets.to(trainer.device, non_blocking=True)

            with mp.autocast():
                outputs = trainer.model(inputs)
                loss = criterion(outputs, targets) / accum.accumulation_steps

            mp.backward(loss)
            total_loss += loss.item() * accum.accumulation_steps
            num_batches += 1

            if accum.step():
                mp.step(optimizer)

        avg_loss = total_loss / max(num_batches, 1)

        # ---- Evaluate ----
        val_metrics = trainer.evaluate(test_loader)

        if trainer.rank == 0:
            logger.info(
                "Epoch %d/%d — train_loss: %.4f, val_loss: %.4f",
                epoch, epochs, avg_loss, val_metrics["val_loss"],
            )

    # ---- Save ----
    trainer.save_checkpoint("mnist_ddp_final.pt")
    trainer.destroy()


if __name__ == "__main__":
    main()
