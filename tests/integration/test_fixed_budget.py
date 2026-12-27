"""Regression checks independent of locally downloaded MNIST images."""

import csv
from pathlib import Path

import numpy as np
import pytest

from tools.fixed_budget import mnist, mvm, sensitivity
from tools.fixed_budget.__main__ import verify

REFERENCE = Path(__file__).resolve().parents[2] / "examples" / "fixed_budget"


def test_mvm():
    tables = {}
    mvm.simulate(lambda key, rows: tables.update({key: list(rows)}))
    assert len(tables["mvm_trials"]) == 1500
    assert len(tables["fig4e"]) == 169**2
    results = tables["mvm"]
    assert [r["design"] for r in results[::5]] == ["1P", "4P", "4P_4states", "10P", "4P_star"]
    expected = [
        [3.75, 4.63, 5.52, 4.63, 5.53],
        [6.15, 9.20, 10.29, 9.24, 10.91],
        [9.09, 10.58, 10.31, 11.02, 11.05],
        [8.59, 11.67, 11.42, 12.08, 12.16],
        [6.12, 9.88, 11.39, 9.90, 11.97],
    ]
    computed = np.array([r["MC"] for r in results]).reshape(5, 5)
    np.testing.assert_array_equal(computed.round(2), expected)
    for row in results:
        assert row["f0"] + row["f1"] + row["f2"] == pytest.approx(1)
        assert row["expected"] == pytest.approx(mvm.bits(row["quant"] + row["shot"] + row["read"]))
    np.testing.assert_allclose(
        [results[19][f"f{j}"] for j in range(3)], [0.968781, 0.030235, 0.000984], atol=5e-7
    )
    assert 100 * (1 - tables["fig4d"][-1]["rmse"] / tables["fig4d"][3]["rmse"]) == pytest.approx(
        72.01, abs=0.005
    )


def test_fixed_split_and_sensitivity():
    tables = {}
    sensitivity.simulate(lambda key, rows: tables.update({key: list(rows)}))
    assert len(tables["holdout"]) == 270
    assert len(tables["stress_replicates"]) == 888
    assert tables["threshold"][0]["relative_T_SD"] == pytest.approx(0.0001334, abs=1e-8)
    rev = {
        r["design"]: round(r["bits"], 2)
        for r in tables["transmission_sd"]
        if r["K"] == 2 and r["relative_T_SD"] == 0.003
    }
    assert rev == {"4P_star": 9.34, "10P": 9.08}
    held = {
        (r["design"], r["columns"]): round(r["pooled_bits"], 3) for r in tables["holdout_summary"]
    }
    assert held["10P", 4] == 12.080
    assert held["6P_star", 4] == 11.265
    assert held["4P_star", 6] == 11.994
    for r in tables["counterexample"]:
        assert r["four_planes"] == pytest.approx(r["ten_planes"])


def test_network_noise_and_controls():
    sample = np.random.default_rng(42).random((4, 100, 25), dtype=np.float32)
    direct = mnist.predict(sample, mnist.model(0, "Direct"), None)
    for mode, k in mnist.MODES.items():
        net = mnist.model(0, mode)
        assert net["conv"][0].shape == (k, 2, 3, 25)
        assert net["fc3"][0].shape == (k, 2, 10, 16)
        if mode.startswith("rep"):
            pred, peak, _ = mnist.predict(sample, net, None)
            np.testing.assert_array_equal(pred, direct[0])
            assert peak == pytest.approx(direct[1] / k)
        pred, peak, total = mnist.predict(sample, net, np.random.default_rng([52901, 0, 0, k]))
        assert pred.shape == (4,) and total > peak > 0
    with (REFERENCE / "mnist_runs.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if int(r["draw"]) >= 0]
    assert len(rows) == 45
    means = [
        round(float(np.mean([float(r["accuracy"]) for r in rows if r["mode"] == m])), 3)
        for m in mnist.MODES
    ]
    assert means == [94.804, 94.977, 94.963, 94.824, 94.809]


def test_verify_rejects_modified_file(tmp_path):
    copy = tmp_path / "threshold.csv"
    copy.write_text((REFERENCE / copy.name).read_text().replace("10P", "4P_star"))
    with pytest.raises(ValueError, match="threshold.csv"):
        verify(copy)
