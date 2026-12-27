"""Classifier comparisons for Supplementary Tables 11-14."""

from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

from residual_material_cnn.encoding import encode_matrix

from .mnist import LAYERS, cohort, forward_logits, model

WEIGHTS = Path(__file__).resolve().parents[2] / "examples/fixed_budget/reference_weights.npz"
MODES = ("Direct", "One", "Two")
EXPONENTS = (4, 5, 6, 8)
# The classifier used the displayed Table 9 percentages, not full-precision MVM shares.
OPT = {2: [0.96974, 0.03026], 3: [0.96878, 0.03023, 0.00098]}


def protocol(exponent, k, optimized, seed, draw):
    shares = np.array(OPT[k]) if optimized else np.ones(k)
    key = [52902 if optimized else 52901, seed, draw, k]
    # The high-budget equal-share runs reuse the original Table 14 streams.
    if optimized or exponent != 8:
        key.append(exponent)
    return shares / shares.sum(), key


def networks(seed):
    nets = {mode: model(seed, mode) for mode in MODES}
    nets.update(FP={}, Scaled={})
    errors = []
    with np.load(WEIGHTS, allow_pickle=False) as archive:
        for name in LAYERS:
            prefix = f"s{seed}_{name}_"
            weight = archive[prefix + "weight"].astype(float)
            bias = None if name == "conv" else archive[prefix + "bias"].astype(float)
            nets["FP"][name] = weight, None, bias
            scale = np.max(np.abs(weight), axis=1, keepdims=True)
            scale[scale == 0] = 1
            enc = encode_matrix(weight / scale)
            t = 0.9 ** np.arange(11)
            plus, minus = t[enc.counts[0]]
            scaled = scale * ((plus - minus) * (1.0 / enc.material.contrast))
            nets["Scaled"][name] = scaled, None, bias

            raw = encode_matrix(weight)
            decoded = {"Scaled": scaled}
            for k, mode in enumerate(MODES, 1):
                columns, gain, electronic = nets[mode][name]
                np.testing.assert_array_equal(columns, t[raw.counts[:k]])
                np.testing.assert_array_equal(electronic, bias)
                np.testing.assert_allclose(
                    gain, raw.scales[:k] / raw.material.contrast, rtol=1e-14, atol=0
                )
                decoded[mode] = ((columns[:, 0] - columns[:, 1]) * gain[:, None, None]).sum(0)
            for i, j in np.ndindex(weight.shape):
                errors.append(
                    dict(
                        seed=seed,
                        layer=name,
                        output=i,
                        input=j,
                        weight=weight[i, j],
                        **{
                            mode: decoded[mode][i, j] - weight[i, j]
                            for mode in ("Direct", "Scaled", "One", "Two")
                        },
                    )
                )
    return nets, errors


def metrics(logits, ref, labels):
    pred = logits.argmax(1)
    return dict(
        accuracy=100 * np.mean(pred == labels),
        fp_match=100 * np.mean(pred == ref.argmax(1)),
        logit_rmse=np.sqrt(np.mean((logits - ref) ** 2)),
    )


def summary(runs):
    groups = {}
    for row in runs:
        group = row["budget"], row["mode"], row["split"]
        groups.setdefault(group, []).append(row)
    for (budget, mode, split), rows in groups.items():
        yield dict(
            budget=budget,
            mode=mode,
            split=split,
            **{
                key: np.mean([r[key] for r in rows])
                for key in ("accuracy", "fp_match", "logit_rmse")
            },
            peak_e=max(r["peak_e"] for r in rows),
        )


def display_rows(rows):
    """Reproduce the SI precision without overwriting full-precision values."""
    for row in rows:
        # The original console displayed five decimals before transcription.
        logged = Decimal(format(row["logit_rmse"], ".5f"))
        yield dict(
            budget=row["budget"],
            mode=row["mode"],
            split="Single" if row["mode"] == "Direct" else row["split"],
            accuracy=format(row["accuracy"], ".3f"),
            fp_match=format(row["fp_match"], ".3f"),
            logit_rmse=str(logged.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)),
            peak_e=format(row["peak_e"], ".2e"),
        )


def resources(nets, windows):
    sizes = {name: nets["FP"][name][0].size for name in LAYERS}
    macs = {name: n * (windows if name == "conv" else 1) for name, n in sizes.items()}
    for name, n in sizes.items():
        yield dict(
            layer=name,
            weights=n,
            weight_pct=100 * n / sum(sizes.values()),
            macs=macs[name],
            mac_pct=100 * macs[name] / sum(macs.values()),
            direct_columns=2 * n,
            one_columns=4 * n,
            two_columns=6 * n,
            one_sites=40 * n,
        )


def baselines(data, truth, save):
    clean, errors, predictions, references = [], [], {}, []
    for seed in range(3):
        nets, rows = networks(seed)
        errors.extend(rows)
        if seed == 0:
            save("resources", resources(nets, data.shape[1]))
        ref = forward_logits(data, nets["FP"], None)[0]
        references.append((nets, ref))
        for mode in ("FP", "Direct", "Scaled", "One", "Two"):
            logits = ref if mode == "FP" else forward_logits(data, nets[mode], None)[0]
            clean.append(dict(seed=seed, mode=mode, **metrics(logits, ref, truth)))
            predictions[f"{mode}_seed{seed}"] = logits.argmax(1)
    save("weight_errors", errors)
    save("clean", clean)
    save(
        "clean_predictions",
        (
            dict(test_index=i, **{k: v[i] for k, v in predictions.items()})
            for i in range(len(truth))
        ),
    )
    return references


def simulate(folder, save):
    data, truth = cohort(folder)
    runs = []
    for seed, (nets, ref) in enumerate(baselines(data, truth, save)):
        for exponent in EXPONENTS:
            budget = 10**exponent
            for k, mode in enumerate(MODES, 1):
                for optimized in [False] if k == 1 else [False, True]:
                    for draw in range(3):
                        shares, key = protocol(exponent, k, optimized, seed, draw)
                        logits, peak, _ = forward_logits(
                            data, nets[mode], np.random.default_rng(key), budget, shares
                        )
                        runs.append(
                            dict(
                                budget=budget,
                                mode=mode,
                                split="Optimised" if optimized else "Equal",
                                seed=seed,
                                draw=draw,
                                rng_key=":".join(map(str, key)),
                                **{f"f{i}": shares[i] if i < k else 0.0 for i in range(3)},
                                **metrics(logits, ref, truth),
                                peak_e=peak,
                            )
                        )
            print(f"Finished classifier seed {seed}, budget {budget}", flush=True)
    save("classifier_runs", runs)
    rows = list(summary(runs))
    save("classifier_summary", rows)
    save("table14_display", display_rows(rows))
