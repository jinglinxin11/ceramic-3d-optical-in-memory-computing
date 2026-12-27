# From optical storage to optical computing: a ceramic-based architecture for three-dimensional in-memory computing

This repository contains the simulation code and source data for the optical
computing architecture and MNIST experiments. The results describe numerical
simulations, not measured hardware performance.

[Source data](examples/fixed_budget) | [Simulation scripts](tools/fixed_budget) | [Training](src/residual_material_cnn/training.py) | [中文说明](docs/residual_material_cnn/README_CN.md) | [MIT licence](LICENSE)

## Reproduce the results

```bash
git clone https://github.com/jinglinxin11/ceramic-3d-optical-in-memory-computing.git
cd ceramic-3d-optical-in-memory-computing
```

For MNIST inference, place `t10k-images-idx3-ubyte.gz` and
`t10k-labels-idx1-ubyte.gz` in `data/MNIST/raw/`. The MVM and sensitivity
analysis do not need MNIST.

Run from the root of this checkout. The command writes new CSV files and
does not download data. Use a fresh output directory for each replay.

```bash
python -m pip install -e ".[fixed-budget]"
python -m tools.fixed_budget all --data data/MNIST/raw --output outputs/shared --verify
```

For a subset, replace `all` with `mvm`, `sensitivity`, `mnist` (original
equal-share draws and controls) or `classifier` (Tables 11-13 and Table 14
continued). Both classifier workflows require the two MNIST test files
and reuse the three bundled models without retraining. The full continuation
evaluates 180 runs of 10,000 images. See the [classifier protocol](docs/CLASSIFIER.md).
For exact random draws use NumPy 2.1.3, SciPy 1.15.3 and PyTorch 2.10.0
on CPU (reference: Python 3.13.5, Windows). For mixed Intel OpenMP
installations set `MKL_THREADING_LAYER=SEQUENTIAL` before starting Python.

## Fixed total budget

The [source CSVs](examples/fixed_budget) use **one shared budget** per
unit input per projection, split across pairs, signs and outputs.
Table 1 uses 10^8 nominal photoelectrons; the classifier sweep uses
10^4, 10^5, 10^6 and 10^8. Counts are Poisson with independent Gaussian
read noise (3 electrons RMS). The optimized three-pair MVM gives **12.16
bits**.

| Result | Data in examples/fixed_budget |
|---|---|
| Fig. 4d-f | fig4d: matched transmission range; fig4e: log10 pair/main ratios and predicted bits; fig4f: pooled noiseless two-correction counts and row percentages |
| Table 1, Supplementary Tables 8, 9 and 10 | codebooks, mvm and mvm_trials. Exclude 4P_star for Table 1. MC and expected are output bits; quant, shot, read are MSE components. Table 9 uses 100 times f0-f2 for opt2/opt3. Table 10 compares 4P_star and 10P. |
| Supplementary Table 11 | weight_errors: signed errors for all 4,833 trained weights, including per-output Scaled. |
| Supplementary Tables 12 and 13, Supplementary Fig. 20 | resources, clean and clean_predictions: layer costs and noiseless inference across five encodings. |
| Supplementary Table 14 (top) and matched-column controls | mnist_runs, noisy_means and mnist_predictions. Direct/One/Two use 1/2/3 pairs; rep2/rep3 repeat Direct. Draw -1 is noiseless. |
| Supplementary Table 14 (continued) | classifier_runs and classifier_summary: four budgets, single/equal/optimized splitting, accuracy, FP agreement, logit RMSE and peak expected counts. table14_recorded contains the historical console values for independent comparison. |
| Supplementary Fig. 30, Note 11 and Table 24 | budget, transmission_sd, threshold, stress, stress_replicates, holdout, holdout_summary and counterexample. Amplitudes and SDs are fractions, not percentages. Use K=2 for Fig. 30. Holdout bits use pooled MSE and frozen splits. |

## MNIST architecture

The network uses **three 5 x 5 convolution kernels with no
convolution bias**, 3 x 3 adaptive average pooling, and **27 -> 32 -> 16 -> 10**
dense layers retaining electronic biases. Each weight uses three residual
differential banks of ten binary depth sites. Offline bounded-float training is
followed by material compilation; the compiled model does not store the original
floating-point weight matrices.

| Item | Recorded value |
| --- | --- |
| Ideal compiled MNIST test accuracy | **94.95% +/- 0.05 percentage points** (seeds 0, 1, 2) |
| Individual test accuracies | 95.00%, 94.96%, 94.88% |
| Difference from the corresponding float reference predictions | 0 / 10,000 per seed |
| Material resources | 1,611 signed weights; 9,666 branch columns; **96,660 binary sites** |
| Bias | No convolution bias; 58 electronic dense biases |

The table above reports noiseless inference. With shot and read noise at
10^8, the mean test accuracies for one and two corrections are **94.98%**
and **94.96%** under equal splitting and **94.96%** and **94.97%** under
optimized splitting. See the [summary](examples/fixed_budget/classifier_summary.csv)
and [individual runs](examples/fixed_budget/classifier_runs.csv).
The [SI display table](examples/fixed_budget/table14_display.csv) preserves
the original two-stage RMSE rounding separately from the numerical summary.

```bash
python -m pip install -e ".[dev]"
python -B -m residual_material_cnn describe
python -B -m pytest tests/unit tests/integration -q
python -B -m residual_material_cnn benchmark
```

The package includes the fixed split and three small compiled examples, but no
raw MNIST images. See the [Chinese module guide](docs/residual_material_cnn/README_CN.md)
and [recorded results](examples/residual_material_cnn/README.md) for training,
standalone inference and write-mask export commands.

See also the [module architecture](docs/residual_material_cnn/ARCHITECTURE.md)
and [contribution checks](CONTRIBUTING.md).

## Earlier experiments

The [per-bank readout benchmark](docs/residual_material_cnn/SELECTED_READOUT.md)
assigns 10^8 nominal photoelectrons to **each bank** before splitting.
Its 12.21-bit result uses a different budget from the 12.16-bit result above.

The [twelve-kernel guide](docs/LEGACY_SIMULATION.md) documents the original
model, its training protocol and the v1.0.0 and v1.1.0 releases. Its results
do not describe the three-kernel network used here.
