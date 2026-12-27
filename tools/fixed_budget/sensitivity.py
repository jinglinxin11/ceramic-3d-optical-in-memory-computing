"""One-factor-at-a-time simulated perturbations; these are not device measurements."""

from itertools import product

import numpy as np
from scipy.optimize import brentq

from .mvm import (
    DESIGNS,
    PHI,
    SEEDS,
    bits,
    encode,
    expected,
    optimal,
    pool,
    project,
    shares_row,
    terms,
)


def transmission_variance(batch, sigma):
    # Independent multiplicative errors in written-site transmission; no recalibration.
    x, _, gains, codes, trans = batch
    variance = trans[codes] ** 2 * np.expm1(codes * np.log1p(sigma**2))
    return np.einsum("b,bsoi,i->", (gains / 16) ** 2, variance, (x * x).mean(0)) / 8


def perturb(batch, design, mode, magnitude, seed, draw):
    planes, _, tau = DESIGNS[design]
    codes = batch[3]
    if mode == "gain":
        return terms(project(batch), magnitude)
    if mode == "site":
        # One static map across all input vectors, keyed independently of the readout.
        rng = np.random.default_rng([draw, seed, planes])
        factors = 1 + magnitude * rng.normal(size=codes.shape + (planes,))
    elif mode == "drift":
        factors = np.full(planes, 1 - magnitude)
    elif mode in ("gradient_up", "gradient_down", "gradient_centre"):
        profile = np.linspace(-1, 1, planes)
        if mode == "gradient_down":
            profile = -profile
        if mode == "gradient_centre":
            order = np.argsort(abs(np.arange(planes) - (planes - 1) / 2), kind="stable")
            profile = profile[order]
        factors = 1 + magnitude * profile
    else:
        raise ValueError(mode)
    depth = np.sum((np.arange(planes) < codes[..., None]) * factors, axis=-1)
    return terms(project(batch, np.exp(np.log(tau) * depth)))


def scan(design, k, batches, shares, stress, replicates):
    for mode in ("site", "gradient_up", "gradient_down", "gradient_centre", "drift", "gain"):
        for amplitude in (0, 0.0001, 0.001, 0.01, 0.05, 0.1):
            values = []
            for draw in range(700, 732 if mode == "site" else 701):
                parts = []
                for seed, batch in zip(SEEDS, batches, strict=True):
                    co = perturb(batch, design, mode, amplitude, seed, draw)
                    parts.append(sum(expected(co, PHI, shares)))
                mse = np.mean(parts)
                values.append(mse)
                replicates.append(
                    dict(
                        design=design,
                        K=k,
                        mode=mode,
                        amplitude=amplitude,
                        draw=draw if mode == "site" else None,
                        mse=mse,
                        bits=bits(mse),
                    )
                )
            stress.append(
                dict(
                    design=design,
                    K=k,
                    mode=mode,
                    amplitude=amplitude,
                    bits=bits(np.mean(values)),
                    n=len(values),
                    min_bits=bits(max(values)),
                    max_bits=bits(min(values)),
                )
            )


def nonuniform():
    masks = {sum(i * x for i, x in enumerate(z, 1)): z for z in product((0, 1), repeat=4)}
    for j in range(11):
        mask = masks[j]
        yield dict(
            total=j,
            mask="mask:" + "".join(map(str, mask)),
            four_planes=np.prod(0.9 ** (np.arange(1, 5) * mask)),
            ten_planes=0.9**j,
        )


def simulate(save):
    budget, stress, replicates, held, trans, summary = [], [], [], [], [], []
    for name in ["4P_star", "10P", "6P_star"]:
        planes = DESIGNS[name][0]
        for k in (1, 2, 3):
            batches = [encode(name, seed, k) for seed in SEEDS]
            co = pool(terms(project(batch)) for batch in batches)
            f = optimal(co, PHI)
            nominal = sum(expected(co, PHI, f))
            for phi in 10.0 ** np.arange(4, 11):
                for label, frac in [("equal", np.ones(k) / k), ("optimal", optimal(co, phi))]:
                    e = expected(co, phi, frac)
                    budget.append(
                        dict(
                            design=name,
                            K=k,
                            columns=2 * k,
                            positions=2 * k * planes,
                            phi=phi,
                            split=label,
                            bits=bits(sum(e)),
                            quant=e[0],
                            shot=e[1],
                            read=e[2],
                            **shares_row(frac),
                        )
                    )
            errors = []
            for seed in range(100, 130):
                # Never refit the split to the additional matrices.
                mse = sum(expected(terms(project(encode(name, seed, k))), PHI, f))
                errors.append(mse)
                held.append(dict(design=name, K=k, seed=seed, expected_mse=mse, bits=bits(mse)))
            summary.append(
                dict(
                    design=name,
                    columns=2 * k,
                    positions=2 * k * planes,
                    pooled_bits=bits(np.mean(errors)),
                    **shares_row(f),
                )
            )
            if k == 1 or name == "6P_star":
                continue

            def precision(sd, data=batches, baseline=nominal):
                return bits(baseline + np.mean([transmission_variance(x, sd) for x in data]))

            for sd in (0, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03):
                trans.append(dict(design=name, K=k, relative_T_SD=sd, bits=precision(sd)))
            if name == "10P" and k == 2:
                threshold = brentq(lambda a, fn=precision: fn(a) - 12, 0, 0.01)
                save("threshold", [dict(design=name, K=k, bits=12, relative_T_SD=threshold)])
            scan(name, k, batches, f, stress, replicates)
    save("budget", budget)
    save("stress", stress)
    save("stress_replicates", replicates)
    save("holdout", held)
    save("holdout_summary", summary)
    save("transmission_sd", trans)
    save("counterexample", nonuniform())
