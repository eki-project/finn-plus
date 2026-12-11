"""Tasks of the NAS experiments: the dataset a search space is built for.

A task names the dataset, the network input and output sizes, how the data is loaded and the
training defaults that differ from :class:`finn.nas.train.TrainConfig`. A search space refers
to its task by name (``SpaceConfig.task``), so every experiment driver finds the data through
the space configuration of a run. Loading is deferred: importing this module needs neither
torch nor the datasets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch
    from collections.abc import Callable
    from pathlib import Path

    from finn.nas.data import ImageDataset


@dataclass(frozen=True)
class Task:
    """One classification task of the NAS experiments."""

    name: str
    #: ``(C, H, W)`` of the network input (1-D signals are images of height 1).
    input_shape: tuple[int, int, int]
    num_classes: int
    #: ``load(root, device) -> ImageDataset``; ``root`` is the dataset directory of the task.
    loader: Callable[..., ImageDataset]
    #: Overrides of the ``TrainConfig`` defaults for this task (batch size, augmentation, ...).
    train_defaults: dict[str, Any] = field(default_factory=dict)
    description: str = ""

    def load(self, root: str | Path, device: torch.device | str = "cpu") -> ImageDataset:
        """Load the dataset of the task from ``root`` onto ``device``."""
        return self.loader(root, device=device)


def _load_cifar10(root: str | Path, device: torch.device | str = "cpu") -> ImageDataset:
    """Load CIFAR-10 (late import: torch and torchvision)."""
    from finn.nas.data import load_cifar10

    return load_cifar10(root, device=device)


def _load_radioml(root: str | Path, device: torch.device | str = "cpu") -> ImageDataset:
    """Load the RadioML 2018.01A subset (late import: torch and h5py)."""
    from finn.nas.data import load_radioml

    return load_radioml(root, device=device)


#: The registered tasks by name.
TASKS: dict[str, Task] = {}


def register_task(task: Task) -> Task:
    """Add ``task`` to the registry (replacing a task of the same name)."""
    TASKS[task.name] = task
    return task


register_task(
    Task(
        name="cifar10",
        input_shape=(3, 32, 32),
        num_classes=10,
        loader=_load_cifar10,
        description="CIFAR-10 image classification (45k/5k/10k train/validation/test split)",
    )
)
register_task(
    Task(
        name="radioml",
        input_shape=(2, 1, 1024),
        num_classes=24,
        loader=_load_radioml,
        train_defaults={"batch_size": 1024, "augment": False},
        description="RadioML 2018.01A modulation classification, stratified subset at SNR >= 0 dB "
        "(98k/25k/25k train/validation/test frames of 2 x 1024 samples, stored as one-row images)",
    )
)


def get_task(name: str) -> Task:
    """Return the task called ``name``."""
    try:
        return TASKS[name]
    except KeyError:
        raise ValueError(f"unknown task {name!r}, available: {sorted(TASKS)}") from None
