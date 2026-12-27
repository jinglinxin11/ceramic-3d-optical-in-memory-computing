"""Equal-share inference for the ten-plane classifier, including matched-column controls."""

import hashlib

import numpy as np
import torch
import torch.nn.functional as F

from residual_material_cnn.data import MNIST_MD5, parse_idx
from residual_material_cnn.resources import bundled_model

MODES = {"Direct": 1, "One": 2, "Two": 3, "rep2": 2, "rep3": 3}
LAYERS = ("conv", "fc1", "fc2", "fc3")


def cohort(folder):
    def read(name):
        raw = (folder / name).read_bytes()
        if hashlib.md5(raw).hexdigest() != MNIST_MD5[name]:
            raise ValueError(f"Unexpected MNIST test file: {name}")
        return torch.from_numpy(parse_idx(raw))

    images = read("t10k-images-idx3-ubyte.gz").float()[:, None] / 255
    labels = read("t10k-labels-idx1-ubyte.gz").numpy().astype(np.int64)
    windows = F.unfold(F.avg_pool2d(images, 2), 5).transpose(1, 2).contiguous()
    return windows.numpy(), labels


def model(seed, mode):
    k = MODES[mode]
    trans = 0.9 ** np.arange(11)
    gain = 1 / (1 - 0.9**10)
    net = {}
    with bundled_model(seed) as path, np.load(path, allow_pickle=False) as archive:
        for name in LAYERS:
            columns = trans[archive[name + "_counts"][:k]]
            gains = gain * archive[name + "_scales"][:k]
            if mode.startswith("rep"):
                columns = np.repeat(columns[:1], k, axis=0)
                gains = np.full(k, gain / k)
            bias = None if name == "conv" else archive[name + "_bias"].astype(float)
            net[name] = (columns, gains, bias)
    return net


def forward_logits(data, net, rng, budget=1e8, shares=None):
    """Preserve batch/layer/detector order: changing it changes the noise stream."""
    logits = []
    peak = total = 0.0
    for start in range(0, len(data), 256):
        values = data[start : start + 256]
        for name in LAYERS:
            columns, gains, bias = net[name]
            scale = np.maximum(1, values.max(axis=-1, keepdims=True))
            x = values / scale
            total += x.sum()
            if gains is None:  # Electronic FP or noiseless per-output Scaled baseline.
                values = (x @ columns.T) * scale
            else:
                k, _, outputs, inputs = columns.shape
                y = (x @ columns.reshape(-1, inputs).T).reshape(*x.shape[:-1], k, 2, outputs)
                factor = (
                    budget / (2 * k * outputs)
                    if shares is None
                    else budget * shares[:, None, None] / (2 * outputs)
                )
                lam = y * factor
                peak = max(peak, lam.max())
                if rng is not None:
                    y = (rng.poisson(lam) + 3 * rng.standard_normal(y.shape)) / factor
                values = ((y[..., 0, :] - y[..., 1, :]) * gains[:, None]).sum(axis=-2) * scale
            if name == "conv":
                maps = torch.from_numpy(values).transpose(1, 2).reshape(-1, 3, 10, 10)
                values = F.adaptive_avg_pool2d(maps.relu(), 3).flatten(1).numpy()
            else:
                values += bias
                if name != "fc3":
                    values = np.maximum(values, 0)
        logits.append(values)
    return np.concatenate(logits), peak, total * budget / len(data)


def predict(data, net, rng):
    logits, peak, total = forward_logits(data, net, rng)
    return logits.argmax(1), peak, total


def simulate(folder, save):
    data, truth = cohort(folder)
    rows, predictions = [], {}
    confusion = np.zeros((10, 10), dtype=int)
    for seed in range(3):
        for mode, k in MODES.items():
            net = model(seed, mode)
            for draw in range(0 if mode.startswith("rep") else -1, 3):
                rng = None if draw < 0 else np.random.default_rng([52901, seed, draw, k])
                pred, peak, budget = predict(data, net, rng)
                tag = "clean" if draw < 0 else f"draw{draw}"
                predictions[f"{mode}_seed{seed}_{tag}"] = pred
                if draw < 0 and mode == "Two":
                    confusion += np.bincount(10 * truth + pred, minlength=100).reshape(10, 10)
                rows.append(
                    dict(
                        seed=seed,
                        draw=draw,
                        mode=mode,
                        n=len(truth),
                        accuracy=100 * np.mean(pred == truth),
                        peak_e=peak,
                        mean_budget_e=budget,
                    )
                )
        print(f"Finished MNIST seed {seed}", flush=True)

    save("mnist_runs", rows)
    save(
        "mnist_predictions",
        ({"test_index": i, **{k: v[i] for k, v in predictions.items()}} for i in range(len(truth))),
    )
    save(
        "fig4f",
        (
            dict(
                true_digit=i,
                predicted_digit=j,
                count=confusion[i, j],
                row_pct=100 * confusion[i, j] / confusion[i].sum(),
            )
            for i in range(10)
            for j in range(10)
        ),
    )
    summary = []
    for mode in MODES:
        means = [
            np.mean(
                [
                    r["accuracy"]
                    for r in rows
                    if r["mode"] == mode and r["seed"] == seed and r["draw"] >= 0
                ]
            )
            for seed in range(3)
        ]
        summary.append(
            dict(
                mode=mode,
                seed0=means[0],
                seed1=means[1],
                seed2=means[2],
                mean=np.mean(means),
                sample_sd=np.std(means, ddof=1),
            )
        )
    save("noisy_means", summary)
