"""Classification data for NAS experiments, held as tensors on the training device.

The candidate networks are tiny and are trained for only a few epochs each, but there are many
of them. Keeping the whole dataset on the device and augmenting in batches there avoids data
loader worker processes entirely, which is what dominates the run time for such small models.

Two datasets are provided: CIFAR-10 (:func:`load_cifar10`) and a fixed stratified subset of
RadioML 2018.01A (:func:`load_radioml`), whose I/Q frames are stored as images of height 1.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import torch
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

#: Environment variable naming the directory for assembled dataset subsets (see
#: :func:`load_radioml`); defaults to the system's temporary directory.
DATA_CACHE_ENV = "FINN_NAS_DATA_CACHE"
#: File names :func:`load_radioml` looks for inside a dataset directory.
RADIOML_FILE_NAMES = ("data.hdf5", "GOLD_XYZ_OSC.0001_1024.hdf5")
#: The parts of a dataset, in the order :func:`load_radioml` draws them from a cell.
SPLITS = ("train", "val", "test")


@dataclass
class ImageDataset:
    """A labelled image dataset split into train, validation and test parts.

    Samples are stored as tensors of shape (N, C, H, W) (``uint8`` images by default,
    sequences as images of height 1); :meth:`to_input` converts a batch to the float
    representation the networks consume. The validation part is split off the training data
    so that architecture selection never touches the test set.
    """

    train_x: torch.Tensor
    train_y: torch.Tensor
    val_x: torch.Tensor
    val_y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor
    num_classes: int
    #: Converts a stored batch to the network input (default: :func:`to_input`, ``uint8``
    #: pixels to Q1.7). Datasets of other tasks store their samples differently.
    input_fn: Callable[[torch.Tensor], torch.Tensor] | None = None
    #: Training augmentation of a stored batch, ``augment_fn(batch, generator)`` (default:
    #: :func:`augment`, crop and flip). ``False`` disables augmentation for the dataset.
    augment_fn: Callable[[torch.Tensor, torch.Generator], torch.Tensor] | bool | None = None
    #: Optional group of every validation / test sample as an index into ``group_names`` (for
    #: RadioML the SNR level of the frame). Training then also reports the accuracy per group.
    val_group: torch.Tensor | None = None
    test_group: torch.Tensor | None = None
    #: What the groups are (e.g. ``"snr_db"``) and the name of each one (e.g. ``"30"``).
    group_key: str = "group"
    group_names: tuple[str, ...] = ()

    @property
    def input_shape(self) -> tuple[int, int, int]:
        """Shape (C, H, W) of one image."""
        return tuple(self.train_x.shape[1:])  # type: ignore[return-value]

    def to(self, device: torch.device | str) -> ImageDataset:
        """Return a copy with all tensors on ``device``."""
        return replace(
            self,
            train_x=self.train_x.to(device),
            train_y=self.train_y.to(device),
            val_x=self.val_x.to(device),
            val_y=self.val_y.to(device),
            test_x=self.test_x.to(device),
            test_y=self.test_y.to(device),
            val_group=None if self.val_group is None else self.val_group.to(device),
            test_group=None if self.test_group is None else self.test_group.to(device),
        )

    def to_input(self, batch: torch.Tensor) -> torch.Tensor:
        """Convert a stored batch to the float tensor the networks consume."""
        return (self.input_fn or to_input)(batch)

    def augment(self, batch: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        """Apply the training augmentation of the dataset to a stored batch."""
        if self.augment_fn is False:
            return batch
        if self.augment_fn is None or self.augment_fn is True:
            return augment(batch, generator)
        return self.augment_fn(batch, generator)


def to_input(images: torch.Tensor) -> torch.Tensor:
    """Convert ``uint8`` images to the network input: signed fixed point in [-1, 1).

    Pixel ``p`` becomes ``p / 128 - 1``, i.e. exactly the 8 bit Q1.7 values that the input
    quantizer of the candidate networks (see ``finn.nas.space.build.input_quantizer``)
    represents, so the quantizer is lossless and the accelerator consumes the raw pixels. No
    mean/std normalization on purpose: the first layer's batch norm takes over that role.
    """
    return images.float().div_(128.0).sub_(1.0)


def split_train_val(
    images: torch.Tensor, labels: torch.Tensor, val_size: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split off ``val_size`` random samples as validation set, deterministically for ``seed``."""
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(images.shape[0], generator=generator)
    val_idx, train_idx = perm[:val_size], perm[val_size:]
    return images[train_idx], labels[train_idx], images[val_idx], labels[val_idx]


def load_cifar10(
    root: str | Path,
    device: torch.device | str = "cpu",
    val_size: int = 5000,
    seed: int = 0,
    download: bool = True,
) -> ImageDataset:
    """Load CIFAR-10 (downloading it to ``root`` on first use) as an :class:`ImageDataset`."""
    from torchvision.datasets import CIFAR10

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    train = CIFAR10(str(root), train=True, download=download)
    test = CIFAR10(str(root), train=False, download=download)
    train_x = torch.from_numpy(train.data).permute(0, 3, 1, 2).contiguous()
    train_y = torch.tensor(train.targets, dtype=torch.long)
    test_x = torch.from_numpy(test.data).permute(0, 3, 1, 2).contiguous()
    test_y = torch.tensor(test.targets, dtype=torch.long)
    train_x, train_y, val_x, val_y = split_train_val(train_x, train_y, val_size, seed)
    dataset = ImageDataset(train_x, train_y, val_x, val_y, test_x, test_y, num_classes=10)
    return dataset.to(device)


def augment(images: torch.Tensor, generator: torch.Generator, pad: int = 4) -> torch.Tensor:
    """Random crop (after reflection padding) and random horizontal flip of a ``uint8`` batch.

    Vectorized over the batch so it can run on the device the images already live on.
    """
    n, _, h, w = images.shape
    device = images.device
    padded = torch.nn.functional.pad(images.float(), (pad, pad, pad, pad), mode="reflect")
    dy = torch.randint(0, 2 * pad + 1, (n,), generator=generator, device=device)
    dx = torch.randint(0, 2 * pad + 1, (n,), generator=generator, device=device)
    flip = torch.rand(n, generator=generator, device=device) < 0.5
    rows = (torch.arange(h, device=device)[None, :] + dy[:, None])[:, :, None]
    cols = torch.arange(w, device=device)[None, :].expand(n, w)
    cols = torch.where(flip[:, None], w - 1 - cols, cols) + dx[:, None]
    cols = cols[:, None, :]
    batch = torch.arange(n, device=device)[:, None, None]
    # advanced indexing yields (N, H, W, C); move channels back to position 1
    cropped = padded[batch, :, rows, cols].permute(0, 3, 1, 2)
    return cropped.to(images.dtype)


def proxy_batch(
    dataset: ImageDataset, batch_size: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw a fixed random training minibatch (network inputs and labels) for zero-cost proxies."""
    generator = torch.Generator().manual_seed(seed)
    idx = torch.randperm(dataset.train_x.shape[0], generator=generator)[:batch_size]
    idx = idx.to(dataset.train_x.device)
    return dataset.to_input(dataset.train_x[idx]), dataset.train_y[idx]


def radioml_input(frames: torch.Tensor) -> torch.Tensor:
    """Convert stored RadioML frames to the network input: half the amplitude, clipped to Q1.7.

    FINN's VGG-10 reference quantizes the range [-2, 2] to 8 bits; halving maps it onto the
    [-1, 127/128] range of the candidates' input quantizer (see
    ``finn.nas.space.build.input_quantizer``), which then only rounds.
    """
    return frames.float().mul(0.5).clamp_(-1.0, 127.0 / 128.0)


def find_radioml_file(root: str | Path) -> Path:
    """Return the RadioML HDF5 file ``root`` refers to: the file itself or one of
    :data:`RADIOML_FILE_NAMES` inside the directory ``root``."""
    root = Path(root)
    if root.is_file():
        return root
    for name in RADIOML_FILE_NAMES:
        if (root / name).is_file():
            return root / name
    raise FileNotFoundError(f"No RadioML file ({', '.join(RADIOML_FILE_NAMES)}) in {root}.")


def _radioml_layout(h5_file: Any) -> tuple[int, list[int], int]:
    """Return ``(classes, SNR levels in dB, frames per cell)`` of an opened RadioML file.

    The file is ordered by modulation, then by SNR, with a constant number of frames per
    (modulation, SNR) cell; the layout is read from the SNR column so that reduced files with
    the same structure load as well.
    """
    import numpy as np

    num_frames, num_classes = h5_file["Y"].shape
    snr = np.asarray(h5_file["Z"][: num_frames // num_classes, 0])
    changes = np.flatnonzero(np.diff(snr)) + 1
    cell = int(changes[0]) if changes.size else int(snr.shape[0])
    levels = [int(value) for value in snr[::cell]]
    regular = snr.shape[0] == cell * len(levels) and bool((snr == np.repeat(levels, cell)).all())
    if not regular or len(set(levels)) != len(levels) or num_frames % num_classes:
        raise ValueError("Unexpected RadioML layout: frames are not ordered by modulation, SNR.")
    return num_classes, levels, cell


def _read_radioml_subset(
    path: Path, per_cell: tuple[int, int, int], min_snr_db: float, seed: int
) -> dict[str, Any]:
    """Assemble the stratified subset of ``path``: per (class, SNR) cell with SNR at or above
    ``min_snr_db`` a seeded random choice of disjoint train, validation and test frames.

    Every cell is read as one contiguous slice. Its choice depends only on ``seed`` and the
    position of the cell, so that the frames drawn from a cell do not change with the SNR
    threshold.
    """
    import h5py
    import numpy as np

    parts: dict[str, list[Any]] = {f"{split}_{kind}": [] for split in SPLITS for kind in "xyg"}
    # No file lock: the dataset is never written, and locking fails on read-only shares.
    with h5py.File(path, "r", locking=False) as h5_file:
        num_classes, levels, cell = _radioml_layout(h5_file)
        if sum(per_cell) > cell:
            raise ValueError(f"{sum(per_cell)} frames per cell requested, the file has {cell}.")
        selected = [index for index, level in enumerate(levels) if level >= min_snr_db]
        if not selected:
            raise ValueError(f"No SNR level at or above {min_snr_db} dB in {path}.")
        bounds = np.cumsum((0, *per_cell))
        for label in range(num_classes):
            for group, snr_index in enumerate(selected):
                start = (label * len(levels) + snr_index) * cell
                one_hot = h5_file["Y"][start]
                found = (int(one_hot.argmax()), int(h5_file["Z"][start + cell - 1, 0]))
                if found != (label, levels[snr_index]) or int(one_hot.sum()) != 1:
                    raise ValueError(f"Unexpected RadioML layout at frame {start} of {path}.")
                frames = h5_file["X"][start : start + cell]
                order = np.random.default_rng([seed, label, snr_index]).permutation(cell)
                for split, low, high in zip(SPLITS, bounds[:-1], bounds[1:], strict=True):
                    chosen = np.sort(order[low:high])
                    # (n, L, 2) samples-first I/Q -> (n, 2, 1, L): channels, one row, length.
                    parts[f"{split}_x"].append(
                        np.ascontiguousarray(frames[chosen].transpose(0, 2, 1)[:, :, None, :])
                    )
                    parts[f"{split}_y"].append(np.full(chosen.shape[0], label, dtype=np.int64))
                    parts[f"{split}_g"].append(np.full(chosen.shape[0], group, dtype=np.int64))
    subset: dict[str, Any] = {
        name: torch.from_numpy(np.concatenate(chunks)) for name, chunks in parts.items()
    }
    for split in SPLITS:
        subset[f"{split}_x"] = subset[f"{split}_x"].float()
    del subset["train_g"]  # only the evaluated parts report per group
    subset["num_classes"] = num_classes
    subset["snr_db"] = [levels[index] for index in selected]
    return subset


def radioml_cache_file(
    path: Path,
    per_cell: tuple[int, int, int],
    min_snr_db: float,
    seed: int,
    cache_dir: str | Path | None = None,
) -> Path:
    """Return where the assembled subset of ``path`` with these parameters is cached.

    The directory is ``cache_dir``, else the one named by ``FINN_NAS_DATA_CACHE``, else the
    system's temporary directory (the dataset directory itself may be read-only). The name
    identifies the subset parameters and the size and modification time of the source file.
    """
    directory = Path(cache_dir or os.environ.get(DATA_CACHE_ENV) or tempfile.gettempdir())
    stat = path.stat()
    source = hashlib.sha256(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()
    sizes = "-".join(str(count) for count in per_cell)
    return directory / f"radioml_{sizes}_snr{min_snr_db:g}_seed{seed}_{source[:12]}.pt"


def load_radioml(
    root: str | Path,
    device: torch.device | str = "cpu",
    train_per_cell: int = 256,
    val_per_cell: int = 64,
    test_per_cell: int = 64,
    min_snr_db: float = 0.0,
    seed: int = 0,
    cache_dir: str | Path | None = None,
) -> ImageDataset:
    """Load a fixed stratified subset of RadioML 2018.01A as an :class:`ImageDataset`.

    ``root`` is the HDF5 file or a directory containing it (:data:`RADIOML_FILE_NAMES`). Per
    (modulation, SNR) cell with an SNR of at least ``min_snr_db`` the subset holds
    ``train_per_cell``, ``val_per_cell`` and ``test_per_cell`` disjoint frames, chosen
    deterministically for ``seed``: with the defaults 16 SNR levels (0 to 30 dB) and 98304 /
    24576 / 24576 frames. Frames are stored as float tensors of shape ``(N, 2, 1, 1024)`` (I and
    Q as channels of a one-row image); :func:`radioml_input` turns them into the network input
    and there is no augmentation. The validation and test samples carry their SNR level as
    group (``group_key`` ``"snr_db"``), so training reports the accuracy per SNR.

    Assembling the subset reads every selected cell of the 20 GB file once; the result is
    cached as one tensor file (see :func:`radioml_cache_file`) that later calls load instead.
    """
    path = find_radioml_file(root)
    per_cell = (train_per_cell, val_per_cell, test_per_cell)
    cache = radioml_cache_file(path, per_cell, min_snr_db, seed, cache_dir)
    if cache.is_file():
        subset = torch.load(cache, map_location="cpu", weights_only=True)
    else:
        subset = _read_radioml_subset(path, per_cell, min_snr_db, seed)
        cache.parent.mkdir(parents=True, exist_ok=True)
        # Write under a unique name first: concurrent jobs may assemble the same subset.
        partial = cache.with_name(f"{cache.name}.{os.getpid()}.{uuid.uuid4().hex}.part")
        torch.save(subset, partial)
        partial.replace(cache)
    dataset = ImageDataset(
        subset["train_x"],
        subset["train_y"],
        subset["val_x"],
        subset["val_y"],
        subset["test_x"],
        subset["test_y"],
        num_classes=subset["num_classes"],
        input_fn=radioml_input,
        augment_fn=False,
        val_group=subset["val_g"],
        test_group=subset["test_g"],
        group_key="snr_db",
        group_names=tuple(str(level) for level in subset["snr_db"]),
    )
    return dataset.to(device)
