"""Shared-budget MVM: 16 inputs, 8 outputs, unit span on either side of zero."""

import numpy as np
from scipy.optimize import brentq

PHI = 1e8
SEEDS = (41, 42, 43)
DESIGNS = {
    "1P": (1, 2, 0.9),
    "4P": (4, 2, 0.9),
    "4P_4states": (4, 4, 0.9),
    "10P": (10, 2, 0.9),
    "4P_star": (4, 2, 0.9**2.5),
    "6P_star": (6, 2, 0.9 ** (10 / 6)),
}
METHODS = {"pair": 1, "two": 2, "three": 3, "opt2": 2, "opt3": 3}


def codebook(planes, states, tau):
    trans = tau ** (np.arange(planes * (states - 1) + 1) / (states - 1))
    w = (np.subtract.outer(trans, trans) / (1 - trans[-1])).round(14)
    # Reverse both axes so zero uses the most attenuating identical pair.
    grid, idx = np.unique(w[::-1, ::-1], return_index=True)
    loc = len(trans) - 1 - np.array(np.unravel_index(idx, w.shape))
    return trans, grid, loc, np.max(np.diff(grid)) / 2


def encode(design, seed, k):
    trans, grid, loc, alpha = codebook(*DESIGNS[design])
    rng = np.random.default_rng(seed)
    weights = rng.uniform(-1, 1, (8, 16))
    x = rng.random((128, 16))
    residual = weights.copy()
    codes = []
    for _ in range(k):
        ind = np.searchsorted((grid[1:] + grid[:-1]) * 0.5, residual)
        codes.append(loc[:, ind])
        residual = (residual - grid[ind]) / alpha
    gains = alpha ** np.arange(k) / (1 - trans[-1])
    return x, x @ weights.T / 16, gains, np.array(codes), trans


def project(batch, transmission=None):
    x, target, gains, codes, trans = batch
    if transmission is None:
        transmission = trans[codes]
    # Axes: input vector, pair, sign, output. Inputs add as intensities.
    sums = np.einsum("vi,bsoi->vbso", x, transmission, optimize=True)
    return sums, target, gains


def terms(projection, gain_error=0):
    """Encoding MSE, shot and read coefficients before applying count shares."""
    sums, target, gains = projection
    h = gains[None, :, None] / 16
    gain = np.ones((len(gains), 2, 1))
    gain[0, 0] += gain_error
    val = sums * gain
    err = ((val[:, :, 0] - val[:, :, 1]) * h).sum(1) - target
    shot = (h**2 * 16 * ((gain**2) * sums).sum(2)).mean(axis=(0, 2))
    read = 9 * 16**2 * (gains / 16) ** 2 * (gain**2).sum((1, 2))
    return np.mean(err**2), shot, read


def pool(rows):
    return tuple(np.mean(group, axis=0) for group in zip(*rows, strict=True))


def optimal(co, budget):
    """Find a common marginal noise cost with positive shares summing to one."""
    if len(co[1]) == 1:
        return np.ones(1)
    shot, read = co[1] / budget, co[2] / budget**2

    def shares(log_multiplier):
        lam = np.exp(log_multiplier)
        return np.array(
            [
                brentq(lambda p, a=a, b=b: lam * p**3 - a * p - 2 * b, 0, 10, xtol=1e-15)
                for a, b in zip(shot, read, strict=True)
            ]
        )

    lo = np.log(max(shot + 2 * read))
    f = shares(brentq(lambda m: sum(shares(m)) - 1, lo - 1, lo + 30, xtol=1e-14))
    return f / f.sum()


def expected(co, budget, f):
    return np.array([co[0], sum(co[1] / (budget * f)), sum(co[2] / (budget * f) ** 2)])


def bits(mse):
    return np.log2(2 / np.sqrt(12 * mse))


def read(projection, seed, draw, f, optimized):
    sums, target, gains = projection
    rng = np.random.default_rng([91858 if optimized else 91857, 4, len(f), seed, draw])
    factor = PHI * f[:, None, None] / 16
    z = (rng.poisson(factor * sums) + rng.normal(0, 3, size=sums.shape)) / factor
    estimate = ((z[:, :, 0] - z[:, :, 1]) * gains[:, None]).sum(1) / 16
    return np.mean((estimate - target) ** 2)


def shares_row(f):
    return dict(zip(("f0", "f1", "f2"), np.pad(f, (0, 3 - len(f))), strict=True))


def surface(co):
    x, y = np.meshgrid(np.linspace(-3.4, 0, 169), np.linspace(-6.4, 0, 169))
    weights = np.stack([np.ones_like(x), 10.0**x, 10.0**y], axis=-1)
    counts = PHI * weights / weights.sum(axis=-1, keepdims=True)
    precision = bits(co[0] + np.sum(co[1] / counts + co[2] / counts**2, axis=-1))
    for a, b, z in zip(x.flat, y.flat, precision.flat, strict=True):
        yield dict(log10_f1_over_f0=a, log10_f2_over_f0=b, expected_effective_bits=z)


def simulate(save):
    grids, runs, trials, depth = [], [], [], []
    for planes in range(1, 11):
        trans, grid, _, _ = codebook(planes, 2, 0.9 ** (10 / planes))
        mse = sum(np.diff(grid) ** 3) / 24
        depth.append(
            dict(planes=planes, tau=trans[1], signed=len(grid), rmse=np.sqrt(mse), bits=bits(mse))
        )
    for design, config in DESIGNS.items():
        if design == "6P_star":
            continue
        planes, states, tau = config
        trans, grid, _, alpha = codebook(*config)
        gaps = np.diff(grid)
        mse = sum(gaps**3) / 24
        grids.append(
            dict(
                design=design,
                L=planes,
                states=states,
                T=tau,
                Tmin=trans[-1],
                depth_pct=100 * (1 - trans[-1]),
                levels=len(trans),
                signed=len(grid),
                min_gap=min(gaps),
                max_gap=max(gaps),
                alpha=alpha,
                RMSE=np.sqrt(mse),
                bits=bits(mse),
            )
        )
        for method, k in METHODS.items():
            projections = [project(encode(design, seed, k)) for seed in SEEDS]
            co = pool(terms(p) for p in projections)
            opt = method.startswith("opt")
            f = optimal(co, PHI) if opt else np.ones(k) / k
            theory = expected(co, PHI, f)
            draws = []
            for seed, p in zip(SEEDS, projections, strict=True):
                for draw in range(20):
                    value = read(p, seed, draw, f, opt)
                    trials.append(
                        dict(design=design, method=method, seed=seed, draw=draw, mse=value)
                    )
                    draws.append(value)
            pooled = np.mean(draws)
            runs.append(
                dict(
                    design=design,
                    method=method,
                    scenario_nm=633,
                    columns=2 * k,
                    K=k,
                    site_slots=2 * k * planes,
                    MC=bits(pooled),
                    expected=bits(sum(theory)),
                    rmse=np.sqrt(pooled),
                    quant=theory[0],
                    shot=theory[1],
                    read=theory[2],
                    **shares_row(f),
                )
            )
            if design == "10P" and method == "opt3":
                save("fig4e", surface(co))
    save("fig4d", depth)
    save("codebooks", grids)
    save("mvm", runs)
    save("mvm_trials", trials)
