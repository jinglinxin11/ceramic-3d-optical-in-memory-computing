"""Cross-check simulation outputs against the original classifier run records."""

import csv
from pathlib import Path

import numpy as np
import pytest

from tools.fixed_budget import classifier
from tools.fixed_budget.mnist import forward_logits

DATA = Path(__file__).resolve().parents[2] / "examples/fixed_budget"


def read(name):
    with (DATA / f"{name}.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_classifier_workflow_without_download(monkeypatch, tmp_path):
    from tools.fixed_budget.__main__ import writer

    sample = np.random.default_rng(42).random((2, 100, 25), dtype=np.float32)
    monkeypatch.setattr(classifier, "cohort", lambda _: (sample, np.array([3, 5])))
    classifier.simulate(tmp_path, writer(tmp_path, False))
    for name, count in {
        "resources": 4,
        "weight_errors": 4833,
        "clean": 15,
        "clean_predictions": 2,
        "classifier_runs": 180,
        "classifier_summary": 20,
        "table14_display": 20,
    }.items():
        with (tmp_path / f"{name}.csv").open(newline="", encoding="utf-8") as f:
            assert len(list(csv.DictReader(f))) == count


def test_table14_protocol():
    shares, key = classifier.protocol(8, 3, False, 2, 1)
    assert key == [52901, 2, 1, 3]
    assert shares == pytest.approx([1 / 3] * 3)
    assert classifier.protocol(4, 1, False, 0, 0)[1] == [52901, 0, 0, 1, 4]
    shares, key = classifier.protocol(8, 3, True, 2, 1)
    assert key == [52902, 2, 1, 3, 8]
    assert shares == pytest.approx(np.array([96878, 3023, 98]) / 99999)
    data = np.random.default_rng(42).random((4, 100, 25), dtype=np.float32)
    nets, _ = classifier.networks(2)
    logits, peak, _ = forward_logits(data, nets["Two"], np.random.default_rng(key), 10**8, shares)
    assert logits.shape == (4, 10) and np.isfinite(logits).all()
    assert peak > 0
    noiseless = forward_logits(data, nets["Two"], None)
    for budget in (10**4, 10**8):
        out, maximum, _ = forward_logits(data, nets["Two"], None, budget, shares)
        np.testing.assert_array_equal(out, noiseless[0])
        assert maximum == pytest.approx(noiseless[1] * 3 * shares.max() * budget / 1e8)


def test_weight_errors_and_resources():
    errors = []
    for seed in range(3):
        nets, rows = classifier.networks(seed)
        errors.extend(rows)
        resources = list(classifier.resources(nets, 100))
        assert sum(r["weights"] for r in resources) == 1611
        assert sum(r["macs"] for r in resources) == 9036
        assert sum(r["one_sites"] for r in resources) == 64440
    source = read("weight_errors")
    assert len(errors) == len(source) == 4833
    for mode in ("Direct", "Scaled", "One", "Two"):
        np.testing.assert_allclose(
            [r[mode] for r in errors], [float(r[mode]) for r in source], atol=1e-14
        )
    clean = read("clean")
    for mode, expected in zip(
        ("FP", "Direct", "Scaled", "One", "Two"),
        (94.947, 94.813, 94.770, 94.943, 94.947),
        strict=True,
    ):
        assert (
            round(np.mean([float(r["accuracy"]) for r in clean if r["mode"] == mode]), 3)
            == expected
        )


def test_table14_recorded_results():
    records = read("table14_recorded")
    runs = read("classifier_runs")
    original = {
        (r["mode"], r["seed"], r["draw"]): float(r["accuracy"])
        for r in read("mnist_runs")
        if int(r["draw"]) >= 0
    }
    assert len(runs) == 180
    assert len({r["rng_key"] for r in runs}) == 180
    for row in runs:
        k = classifier.MODES.index(row["mode"]) + 1
        shares, key = classifier.protocol(
            len(row["budget"]) - 1,
            k,
            row["split"] == "Optimised",
            int(row["seed"]),
            int(row["draw"]),
        )
        assert row["rng_key"] == ":".join(map(str, key))
        np.testing.assert_allclose([float(row[f"f{i}"]) for i in range(k)], shares)
        if row["budget"] == "100000000" and row["split"] == "Equal":
            assert float(row["accuracy"]) == original[row["mode"], row["seed"], row["draw"]]
        for field in ("accuracy", "fp_match", "logit_rmse", "peak_e"):
            row[field] = float(row[field])
    summary = list(classifier.summary(runs))
    assert len(summary) == len(records) == 20
    displayed = list(classifier.display_rows(summary))
    assert displayed == read("table14_display")
    assert displayed[9]["logit_rmse"] == "1.4249"
    assert displayed[18]["logit_rmse"] == "0.0765"
    for row, archived, reported in zip(summary, records, read("classifier_summary"), strict=True):
        for field in ("budget", "mode", "split"):
            assert row[field] == archived[field] == reported[field]
        for field, spec in (
            ("accuracy", ".3f"),
            ("fp_match", ".3f"),
            ("logit_rmse", ".5f"),
            ("peak_e", ".2e"),
        ):
            assert row[field] == pytest.approx(float(reported[field]), abs=1e-12, rel=1e-12)
            if archived[field]:
                assert format(row[field], spec) == archived[field], (row, field)
    # The final recovery run printed per-draw accuracies but no peak.
    opt = [r["accuracy"] for r in runs if r["budget"] == "100000000" and r["split"] == "Optimised"]
    assert opt == pytest.approx(
        [
            94.97,
            95.06,
            95.05,
            94.98,
            95.03,
            95.05,
            95.00,
            94.97,
            94.98,
            95.03,
            94.94,
            95.00,
            94.88,
            94.88,
            94.88,
            94.89,
            94.89,
            94.91,
        ]
    )
