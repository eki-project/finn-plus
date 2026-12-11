"""Tests of the short-training fidelity study (``finn nas report --train-fidelity``)."""

from __future__ import annotations

import pytest

import json
from pathlib import Path

from finn.nas.experiments.report import render_all
from finn.nas.experiments.train_fidelity import (
    correlation_matrix,
    fidelity_study,
    load_fidelity,
    rank_pair,
    render_fidelity,
    top_k_overlap,
)
from tests.nas.synthetic_runs import training_row, write_training_dir

#: Accuracy of six candidates after a long training (monotone in the candidate index) ...
LONG = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
#: ... after ten epochs (same order) and after three (neighbours swapped pairwise).
MEDIUM = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65]
SHORT = [0.2, 0.1, 0.4, 0.3, 0.6, 0.5]


def _directories(root: Path) -> list[Path]:
    """Three trainings of the same candidates; a seventh one fails in the shortest."""
    dirs = []
    for name, epochs, accuracies in (("e100", 100, LONG), ("e3", 3, SHORT), ("e10", 10, MEDIUM)):
        rows = []
        for i, accuracy in enumerate(accuracies):
            proxies = {"good": 2 * LONG[i], "bad": -LONG[i], "flat": 1.0, "noisy": SHORT[i]}
            rows.append(training_row(f"h{i}", 1000.0 + i, accuracy, epochs=epochs, proxies=proxies))
        if epochs == 3:
            rows.append(training_row("h6", 2000.0, None, epochs=epochs, error="boom"))
        else:
            rows.append(training_row("h6", 2000.0, 0.9, epochs=epochs, proxies={"good": 3.0}))
        dirs.append(write_training_dir(root / name, rows, epochs))
    return dirs


@pytest.mark.util
class TestStatistics:
    """Correlations and top-k overlaps on hand-made rankings."""

    def test_rank_pair(self) -> None:
        long = {f"h{i}": v for i, v in enumerate(LONG)}
        short = {f"h{i}": v for i, v in enumerate(SHORT)}
        stats = rank_pair(short, long)
        # Three swapped neighbour pairs: sum of squared rank differences 6, 3 of 15 pairs
        # discordant.
        assert stats["n"] == 6
        assert stats["spearman"] == pytest.approx(1 - 6 * 6 / (6 * 35))
        assert stats["kendall"] == pytest.approx((12 - 3) / 15)
        # Only shared candidates count; fewer than three or a constant give no correlation.
        assert rank_pair({"h0": 1.0, "x": 2.0}, long)["n"] == 1
        assert (
            rank_pair({"h0": 1.0, "x": 2.0}, long)["spearman"] != rank_pair(short, long)["spearman"]
        )
        flat = rank_pair(dict.fromkeys(long, 1.0), long)
        assert flat["n"] == 6 and flat["spearman"] != flat["spearman"]  # NaN

    def test_top_k_overlap(self) -> None:
        long = {f"h{i}": v for i, v in enumerate(LONG)}
        short = {f"h{i}": v for i, v in enumerate(SHORT)}
        assert top_k_overlap(short, long, 1) == (0, 1)  # h4 against h5
        assert top_k_overlap(short, long, 2) == (2, 2)
        assert top_k_overlap(short, long, 3) == (2, 3)  # {h4, h5, h2} against {h5, h4, h3}
        assert top_k_overlap(short, long, 100) == (6, 6)
        assert top_k_overlap({"h0": 1.0, "zz": 5.0}, long, 3) == (1, 1)
        assert top_k_overlap({}, long, 3) == (0, 0)

    def test_matrix_and_signals(self, tmp_path: Path) -> None:
        runs, matrix, signals = fidelity_study(_directories(tmp_path), ks=(1, 2, 3))
        assert [r.label for r in runs] == ["3 epochs", "10 epochs", "100 epochs"]
        assert matrix == correlation_matrix(runs)
        rho = 1 - 36 / 210
        assert matrix["spearman"][0] == pytest.approx([1.0, rho, rho])
        assert matrix["spearman"][1][2] == pytest.approx(1.0)
        assert matrix["kendall"][2][0] == pytest.approx(0.6)
        # The candidate that failed in the short training is only compared between the others.
        assert matrix["n"] == [[6, 6, 6], [6, 7, 7], [6, 7, 7]]
        by_name = {s["signal"]: s for s in signals}
        assert [s["signal"] for s in signals[:2]] == ["3 epochs", "10 epochs"]
        assert by_name["3 epochs"]["kind"] == "training"
        assert by_name["3 epochs"]["top_k"] == {"1": [0, 1], "2": [2, 2], "3": [2, 3]}
        assert by_name["10 epochs"]["spearman"] == pytest.approx(1.0)
        assert by_name["10 epochs"]["top_k"]["3"] == [3, 3]
        # Proxies come from the rows of the longest training; a negative one is read in its
        # direction for the overlap.
        assert by_name["good"]["kind"] == "proxy" and by_name["good"]["n"] == 7
        assert by_name["good"]["spearman"] == pytest.approx(1.0)
        assert by_name["bad"]["spearman"] == pytest.approx(-1.0)
        assert by_name["bad"]["top_k"]["3"] == [3, 3]
        assert by_name["noisy"]["spearman"] == pytest.approx(rho)
        assert (
            by_name["flat"]["spearman"] is None
            or by_name["flat"]["spearman"] != by_name["flat"]["spearman"]
        )
        assert {"params", "estimated_lut"} <= set(by_name)
        # Sorted: trainings by budget, then proxies by |Spearman|.
        proxies = [s for s in signals if s["kind"] == "proxy" and s["spearman"] == s["spearman"]]
        assert [abs(s["spearman"]) for s in proxies] == sorted(
            (abs(s["spearman"]) for s in proxies), reverse=True
        )

    def test_labels_of_equal_budgets(self, tmp_path: Path) -> None:
        a = write_training_dir(tmp_path / "seed0", [training_row("h0", 1.0, 0.5)], 10)
        b = write_training_dir(tmp_path / "seed1", [training_row("h0", 1.0, 0.6)], 10)
        # Without a configured epoch count the longest training in the rows decides.
        c = write_training_dir(tmp_path / "plain", [training_row("h0", 1.0, 0.6, epochs=4)])
        assert [r.label for r in load_fidelity([a, b, c])] == [
            "4 epochs",
            "10 epochs (seed0)",
            "10 epochs (seed1)",
        ]


@pytest.mark.util
class TestRender:
    """Files of the fidelity study."""

    FIGURES = (
        "train_fidelity_correlation_matrix",
        "train_fidelity_accuracy_scatter",
        "train_fidelity_signals",
    )

    def test_files_and_table(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        written = render_fidelity(_directories(tmp_path), out, ks=(1, 2, 3))
        for name in self.FIGURES:
            for suffix in (".pdf", ".png"):
                assert (out / f"{name}{suffix}").stat().st_size > 0
        assert out / "train_fidelity_summary.md" in written
        table = (out / "train_fidelity_summary.md").read_text()
        assert "| 3 epochs | e3 | 7 / 6 |" in table
        assert "| 3 epochs | 1 | 0.829 (n=6) | 0.829 (n=6) |" in table
        assert "| 100 epochs | 0.6 (n=6) | 1 (n=7) | 1 |" in table
        assert "| 3 epochs | training | 6 | 0.829 | 0.6 | 0 / 1 | 2 / 2 | 2 / 3 |" in table
        assert "| bad | proxy | 6 | -1 | -1 | 1 / 1 | 2 / 2 | 3 / 3 |" in table
        numbers = json.loads((out / "train_fidelity_summary.json").read_text())
        assert [r["epochs"] for r in numbers["runs"]] == [3, 10, 100]
        assert numbers["matrix"]["n"][0] == [6, 6, 6]

    def test_single_and_empty(self, tmp_path: Path) -> None:
        only = write_training_dir(tmp_path / "one", [training_row("h0", 1.0, 0.5)], 10)
        out = tmp_path / "out"
        render_fidelity([only], out)
        assert "Fewer than two trainings" in (out / "train_fidelity_summary.md").read_text()
        empty = tmp_path / "empty"
        empty.mkdir()
        render_fidelity([empty, only], tmp_path / "out2")
        for name in self.FIGURES:
            assert (tmp_path / "out2" / f"{name}.png").exists()

    def test_render_all(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        written = render_all(out, fidelity=_directories(tmp_path))
        assert "## Training fidelity" in (out / "summary.md").read_text()
        assert out / "train_fidelity_signals.pdf" in written
