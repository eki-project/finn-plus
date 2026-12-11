"""Tests of the RadioML task: the stratified subset loader on a synthetic file with the layout
of RadioML 2018.01A, and proxies, calibration and training on one-dimensional candidates."""

from __future__ import annotations

import pytest

import numpy as np
import random
import torch
from pathlib import Path

import finn.nas.data as data
from finn.nas.data import load_radioml, proxy_batch, radioml_cache_file, radioml_input
from finn.nas.space import SearchSpace, SpaceConfig, seed_genotypes

h5py = pytest.importorskip("h5py")

#: Layout of the synthetic file: modulation-major, then SNR, a constant number of frames.
CLASSES = 3
SNR_LEVELS = (-4, 0, 4, 8)
CELL = 12
LENGTH = 16
#: Frames per (class, SNR) cell of the subset: train, validation, test.
SIZES = {"train_per_cell": 5, "val_per_cell": 3, "test_per_cell": 2}


def write_radioml(path: Path, snr_levels: tuple[int, ...] = SNR_LEVELS) -> Path:
    """Write a small file with the datasets and ordering of RadioML 2018.01A.

    The I channel of a frame holds its index in the file (so that tests can tell which frames
    a subset contains), the Q channel its SNR.
    """
    count = CLASSES * len(snr_levels) * CELL
    index = np.arange(count)
    label = index // (len(snr_levels) * CELL)
    snr = np.asarray(snr_levels)[(index // CELL) % len(snr_levels)]
    x = np.empty((count, LENGTH, 2), dtype=np.float32)
    x[:, :, 0] = index[:, None]
    x[:, :, 1] = snr[:, None]
    with h5py.File(path, "w") as h5_file:
        h5_file.create_dataset("X", data=x)
        h5_file.create_dataset("Y", data=np.eye(CLASSES, dtype=np.int64)[label])
        h5_file.create_dataset("Z", data=snr.astype(np.int64)[:, None])
    return path


@pytest.fixture
def radioml_file(tmp_path: Path) -> Path:
    """A synthetic RadioML file under the name the cluster uses."""
    root = tmp_path / "radioml"
    root.mkdir()
    return write_radioml(root / "data.hdf5")


def frame_index(frames: torch.Tensor) -> torch.Tensor:
    """Return the file index of every stored frame (encoded in the I channel)."""
    return frames[:, 0, 0, 0].long()


@pytest.mark.util
class TestLoader:
    """The stratified, cached subset of a RadioML file."""

    def test_subset_is_stratified_disjoint_and_labelled(
        self, radioml_file: Path, tmp_path: Path
    ) -> None:
        dataset = load_radioml(radioml_file, cache_dir=tmp_path / "cache", **SIZES)
        cells = CLASSES * 3  # SNR levels 0, 4 and 8 dB
        assert dataset.train_x.shape == (cells * 5, 2, 1, LENGTH)
        assert dataset.val_x.shape == (cells * 3, 2, 1, LENGTH)
        assert dataset.test_x.shape == (cells * 2, 2, 1, LENGTH)
        assert dataset.train_x.dtype == torch.float32 and dataset.train_y.dtype == torch.long
        assert dataset.input_shape == (2, 1, LENGTH) and dataset.num_classes == CLASSES
        assert (dataset.group_key, dataset.group_names) == ("snr_db", ("0", "4", "8"))
        indices = {}
        for split, x, y, group in (
            ("train", dataset.train_x, dataset.train_y, None),
            ("val", dataset.val_x, dataset.val_y, dataset.val_group),
            ("test", dataset.test_x, dataset.test_y, dataset.test_group),
        ):
            index = frame_index(x)
            indices[split] = set(index.tolist())
            assert len(indices[split]) == len(index)
            # the label and the SNR of every frame are those of its position in the file
            assert torch.equal(y, index // (len(SNR_LEVELS) * CELL))
            snr = x[:, 1, 0, 0]
            assert torch.equal(snr, torch.tensor(SNR_LEVELS)[(index // CELL) % 4].float())
            assert snr.min() >= 0
            # channels first: every sample of a frame carries the same I and Q value here
            assert (x == x[:, :, :, :1]).all()
            if group is not None:
                assert torch.equal(torch.tensor([0.0, 4.0, 8.0])[group], snr)
            # the same number of frames from every (class, SNR) cell
            cell_counts = torch.bincount(index // CELL, minlength=CLASSES * 4).reshape(CLASSES, 4)
            assert (cell_counts[:, 0] == 0).all()
            assert len(set(cell_counts[:, 1:].flatten().tolist())) == 1
        assert indices["train"].isdisjoint(indices["val"])
        assert indices["train"].isdisjoint(indices["test"])
        assert indices["val"].isdisjoint(indices["test"])

    def test_root_may_be_the_file_or_its_directory(self, tmp_path: Path) -> None:
        cache = tmp_path / "cache"
        gold = tmp_path / "gold"
        gold.mkdir()
        path = write_radioml(gold / "GOLD_XYZ_OSC.0001_1024.hdf5")
        from_dir = load_radioml(gold, cache_dir=cache, **SIZES)
        from_file = load_radioml(path, cache_dir=cache, **SIZES)
        assert torch.equal(from_dir.train_x, from_file.train_x)
        with pytest.raises(FileNotFoundError, match="data.hdf5"):
            load_radioml(tmp_path / "cache", cache_dir=cache)

    def test_selection_is_deterministic_and_seeded(
        self, radioml_file: Path, tmp_path: Path
    ) -> None:
        first = load_radioml(radioml_file, cache_dir=tmp_path / "a", **SIZES)
        again = load_radioml(radioml_file, cache_dir=tmp_path / "b", **SIZES)
        other = load_radioml(radioml_file, cache_dir=tmp_path / "a", seed=1, **SIZES)
        for name in ("train_x", "train_y", "val_x", "val_group", "test_x", "test_group"):
            assert torch.equal(getattr(first, name), getattr(again, name)), name
        assert not torch.equal(first.train_x, other.train_x)
        # the frames drawn from a cell do not depend on the SNR threshold
        wider = load_radioml(radioml_file, cache_dir=tmp_path / "a", min_snr_db=-4, **SIZES)
        assert wider.group_names == ("-4", "0", "4", "8")
        assert set(frame_index(first.val_x).tolist()) <= set(frame_index(wider.val_x).tolist())

    def test_subset_is_cached(
        self, radioml_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cache_dir = tmp_path / "cache"
        monkeypatch.setenv(data.DATA_CACHE_ENV, str(cache_dir))
        first = load_radioml(radioml_file, **SIZES)
        cache = radioml_cache_file(radioml_file, (5, 3, 2), 0.0, 0)
        assert cache.parent == cache_dir and cache.is_file()
        assert list(cache_dir.iterdir()) == [cache]
        # other parameters or another source file are other cache entries
        assert radioml_cache_file(radioml_file, (5, 3, 1), 0.0, 0) != cache
        assert radioml_cache_file(radioml_file, (5, 3, 2), 4.0, 0) != cache
        assert radioml_cache_file(radioml_file, (5, 3, 2), 0.0, 1) != cache
        assert radioml_cache_file(radioml_file, (5, 3, 2), 0.0, 0, tmp_path).parent == tmp_path

        def unexpected(*_args: object) -> None:
            raise AssertionError("the HDF5 file was read although the subset is cached")

        monkeypatch.setattr(data, "_read_radioml_subset", unexpected)
        cached = load_radioml(radioml_file, **SIZES)
        assert torch.equal(first.train_x, cached.train_x)
        assert torch.equal(first.test_group, cached.test_group)
        assert cached.group_names == first.group_names
        # without the variable the cache lives in the system's temporary directory
        monkeypatch.delenv(data.DATA_CACHE_ENV)
        monkeypatch.setattr(data.tempfile, "gettempdir", lambda: str(tmp_path / "tmp"))
        assert radioml_cache_file(radioml_file, (5, 3, 2), 0.0, 0).parent == tmp_path / "tmp"

    def test_unexpected_files_are_rejected(self, tmp_path: Path) -> None:
        path = write_radioml(tmp_path / "data.hdf5")
        with pytest.raises(ValueError, match="frames per cell"):
            load_radioml(path, cache_dir=tmp_path, train_per_cell=CELL)
        with pytest.raises(ValueError, match="No SNR level"):
            load_radioml(path, cache_dir=tmp_path, min_snr_db=20, **SIZES)
        with h5py.File(path, "r+") as h5_file:
            h5_file["Z"][CELL + 1, 0] = 30  # a frame of another SNR inside a cell
        with pytest.raises(ValueError, match="layout"):
            load_radioml(path, cache_dir=tmp_path, **SIZES)

    def test_input_is_half_the_amplitude_clipped_to_q1_7(
        self, radioml_file: Path, tmp_path: Path
    ) -> None:
        stored = torch.tensor([-3.0, -2.0, -0.5, 0.0, 1.0, 2.0, 3.0])
        before = stored.clone()
        assert radioml_input(stored).tolist() == [-1.0, -1.0, -0.25, 0.0, 0.5, 127 / 128, 127 / 128]
        assert torch.equal(stored, before)
        dataset = load_radioml(radioml_file, cache_dir=tmp_path / "cache", **SIZES)
        assert dataset.input_fn is radioml_input and dataset.augment_fn is False
        generator = torch.Generator().manual_seed(0)
        assert dataset.augment(dataset.train_x, generator) is dataset.train_x
        inputs, targets = proxy_batch(dataset, 8, seed=0)
        assert inputs.shape == (8, 2, 1, LENGTH) and targets.shape == (8,)
        assert inputs.min() >= -1.0 and inputs.max() <= 127 / 128
        moved = dataset.to("cpu")
        assert torch.equal(moved.val_group, dataset.val_group) and moved.group_key == "snr_db"

    def test_task_registration(self) -> None:
        from finn.nas.tasks import get_task
        from finn.nas.train import TrainConfig

        task = get_task("radioml")
        assert (task.input_shape, task.num_classes) == ((2, 1, 1024), 24)
        config = TrainConfig(**task.train_defaults)
        assert config.batch_size == 1024 and config.augment is False
        seed = seed_genotypes(task.name)["vgg10_like"]
        assert tuple(seed["input_shape"]) == task.input_shape
        assert seed["num_classes"] == task.num_classes


def sequence_dataset(length: int = 64, per_group: int = 96) -> data.ImageDataset:
    """Return a two-class dataset of noisy sequences in three "SNR" groups.

    Class 0 is a constant level, class 1 a square wave; the noise shrinks from group to group,
    so that the accuracy of a trained network rises with the group index.
    """
    generator = torch.Generator().manual_seed(0)
    wave = (torch.arange(length) // 4 % 2).float() * 2.0 - 1.0

    def make(count: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return frames, labels and groups of ``count`` samples per group."""
        labels = torch.arange(3 * count) % 2
        groups = torch.arange(3 * count) // count
        noise = torch.tensor([8.0, 1.0, 0.1])[groups][:, None, None, None]
        clean = torch.where(labels[:, None] == 1, wave[None, :], torch.zeros(length))
        frames = clean[:, None, None, :].expand(-1, 2, 1, -1)
        frames = frames + noise * torch.randn(3 * count, 2, 1, length, generator=generator)
        return frames, labels, groups

    train_x, train_y, _ = make(per_group)
    val_x, val_y, val_group = make(per_group // 2)
    test_x, test_y, test_group = make(per_group // 2)
    return data.ImageDataset(
        train_x,
        train_y,
        val_x,
        val_y,
        test_x,
        test_y,
        num_classes=2,
        input_fn=radioml_input,
        augment_fn=False,
        val_group=val_group,
        test_group=test_group,
        group_key="snr_db",
        group_names=("0", "10", "30"),
    )


@pytest.mark.util
class TestTraining:
    """Training a one-dimensional candidate reports the accuracy per SNR."""

    def test_group_accuracies_of_the_final_network(self) -> None:
        from finn.nas.space import genotype as G
        from finn.nas.space.build import to_module
        from finn.nas.train import TrainConfig, accuracy, train

        dataset = sequence_dataset()
        genotype = G.make_genotype(
            G.sequential(
                G.conv(8, 5, stride=2, weight_bits=4),
                G.batchnorm(),
                G.quant_act(4),
                G.maxpool(4, 4),
            ),
            head_kind="flatten",
            head_weight_bits=4,
            input_shape=(2, 1, 64),
            num_classes=2,
        )
        torch.manual_seed(0)
        model = to_module(genotype)
        config = TrainConfig(epochs=10, batch_size=32, lr=1e-2, augment=False)
        result = train(model, dataset, config, eval_test=True)
        assert result.error is None and not result.diverged and result.epochs_run == 10
        by_snr = result.extra["val_acc_by_snr_db"]
        assert list(by_snr) == ["0", "10", "30"]
        assert all(0.0 <= value <= 1.0 for value in by_snr.values())
        # equal group sizes: the overall accuracy is the mean of the groups
        assert sum(by_snr.values()) / 3 == pytest.approx(result.final_val_acc)
        assert result.final_val_acc == accuracy(
            model, dataset.val_x, dataset.val_y, input_fn=dataset.to_input
        )
        assert result.extra["val_acc_snr_db_30"] == by_snr["30"] > 0.9
        assert by_snr["30"] > by_snr["0"]
        assert set(result.extra) == {
            "val_acc_by_snr_db",
            "val_acc_snr_db_30",
            "test_acc_by_snr_db",
            "test_acc_snr_db_30",
        }
        assert result.to_dict()["extra"] == result.extra
        # without the test split only the validation metrics are reported
        validation_only = train(to_module(genotype), dataset, TrainConfig(epochs=1, batch_size=32))
        assert set(validation_only.extra) == {"val_acc_by_snr_db", "val_acc_snr_db_30"}


def radioml_like_config() -> SpaceConfig:
    """Return the choice lists of the RadioML space with a small parameter budget."""
    return SpaceConfig(
        task="radioml",
        input_shape=(2, 1, 1024),
        num_classes=24,
        max_params=60_000,
        conv_kernels=[1, 3, 5, 7, 9],
        conv_out_channels=[16, 32, 64, 128],
        linear_out_features=[32, 64, 128, 256],
        maxpool_kernels=[2, 4],
        maxpool_strides=[1, 2, 4],
        avgpool_kernels=[2, 4],
    )


@pytest.mark.util
class TestProxiesAndCalibration:
    """Zero-cost proxies and scale calibration on ``(N, 2, 1, 1024)`` inputs."""

    @staticmethod
    def batch(count: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``count`` random frames as network inputs and their labels."""
        generator = torch.Generator().manual_seed(0)
        frames = torch.randn(count, 2, 1, 1024, generator=generator)
        return radioml_input(frames), torch.arange(count) % 24

    def test_calibration_of_the_seed(self) -> None:
        from finn.nas.calibrate import calibrate, synthetic_inputs
        from finn.nas.space.build import to_module

        torch.manual_seed(0)
        net = to_module(seed_genotypes("radioml")["vgg10_like"])
        assert synthetic_inputs((2, 1, 1024), 4).shape == (4, 2, 1, 1024)
        calibrate(net, self.batch(16)[0], steps=3, batch_size=8)
        assert not net.training
        scales = [
            float(module.act_quant.scale())
            for name, module in net.named_modules()
            if name != "input_quant" and hasattr(getattr(module, "act_quant", None), "scale")
        ]
        # 7 conv and 2 FC activations, each with its own data-dependent scale
        assert len(scales) == len({round(scale, 6) for scale in scales}) == 9
        assert all(1e-3 < scale < 100.0 for scale in scales)

    def test_proxies_of_the_seed(self) -> None:
        from finn.nas.space.build import to_module
        from finn.nas.zc import DEFAULT_MEASURES, compute_proxies

        torch.manual_seed(0)
        net = to_module(seed_genotypes("radioml")["vgg10_like"])
        inputs, targets = self.batch()
        result = compute_proxies(net, inputs, targets, num_classes=24, device="cpu")
        assert result.errors == {}
        assert set(result.scores) == set(DEFAULT_MEASURES)
        assert all(np.isfinite(score) for score in result.scores.values())
        # the weights and the learned scales of the nine activations
        assert result.scores["params"] == 160_512 + 9
        # multiply-accumulates of the conv layers along the sequence and of the FC layers
        conv_macs = 1024 * 3 * 2 * 64 + sum(1024 // 2**i * 3 * 64 * 64 for i in range(1, 7))
        assert result.scores["flops"] == conv_macs + 512 * 128 + 128 * 128 + 128 * 24

    def test_sampled_candidates(self) -> None:
        """Random RadioML candidates calibrate and are scored without shape problems."""
        from finn.nas.calibrate import calibrate
        from finn.nas.space.build import to_module
        from finn.nas.zc import compute_proxies

        space = SearchSpace(radioml_like_config())
        inputs, targets = self.batch()
        measures = ["synflow", "snip", "grad_norm", "jacov", "nwot", "params", "flops"]
        finite = 0
        for seed in range(6):
            genotype = space.sample(random.Random(seed))
            torch.manual_seed(seed)
            net = calibrate(to_module(genotype), inputs, steps=2, batch_size=8)
            with torch.no_grad():
                assert net(inputs).shape == (8, 24)
            result = compute_proxies(net, inputs, targets, measures, num_classes=24, device="cpu")
            assert set(result.scores) == set(measures)
            assert np.isfinite(result.scores["params"]) and np.isfinite(result.scores["flops"])
            # a measure may be undefined for a degenerate network, but never for its shape
            assert not any("shape" in error or "size" in error for error in result.errors.values())
            finite += sum(np.isfinite(score) for score in result.scores.values())
        assert finite > 0.8 * 6 * len(measures)
