# Replaying the classifier results

From the repository root, install the fixed-budget dependencies as in
[README](../README.md) and provide the official MNIST test gzip files.
Use a new output directory for each command.

```bash
python -m tools.fixed_budget classifier --data data/MNIST/raw --output outputs/classifier --verify
python -m tools.fixed_budget mnist --data data/MNIST/raw --output outputs/equal --verify
```

The first command covers Supplementary Tables 11-13 and the continuation of
Table 14. The second reproduces the original high-budget equal-share trials,
matched-column controls and the confusion matrix. The `all` command includes
both. Simulations do not read reference CSVs. With `--verify`, each output
is compared with its [archived counterpart](../examples/fixed_budget)
after generation. Use the reference package versions in the README for
numerical replay; changes in random samplers or floating-point operations
can affect the exact draws.

## Checkpoints and noiseless comparisons

`reference_weights.npz` contains only the original floating-point layer
weights and electronic biases, exported from the validation-selected
checkpoints for seeds 0, 1 and 2 (epochs 20, 18 and 20). Keys have the form
`s0_fc1_weight`. There is no convolution bias. The script re-encodes each
weight matrix and checks the transmission columns, gains and biases against
the bundled compiled models before inference.

* **Table 11:** `weight_errors.csv` contains 3 x 1,611 rows. Error is
  decoded minus floating-point weight. Compute the RMS and median absolute
  error over all 4,833 rows, not the mean of per-layer statistics. Scaled
  divides each output row by its largest absolute weight (one for a zero
  row), encodes one differential pair, then restores the scale. One and Two
  start from Direct, not Scaled.
* **Table 12:** `resources.csv` counts weights once, with 100 convolution
  windows per image. Columns per weight are 2, 4 and 6; each has ten sites.
* **Table 13:** `clean.csv` contains the five noiseless comparisons per
  seed. `clean_predictions.csv` is indexed by the zero-based official test
  image number. FP agreement compares predicted labels, not ground truth.

## Table 14 continued

Use the same 10,000 test images in order, batches of 256, three training
seeds and three draws (0-2). There are four tested budgets, not a continuous
grid: 10^4, 10^5, 10^6 and 10^8 nominal photoelectrons per unit input.
Each budget has one Direct, two One and two Two configurations. Direct has
one pair, so the CSV label Equal means Single for this row.

The original sweep used these NumPy `default_rng` integer sequences, where
`s` is training seed, `d` is draw, `K` is pair count and `p` is the
base-10 budget exponent:

| Condition | Sequence |
|---|---|
| Equal, p = 8 (also Table 14 top) | [52901, s, d, K] |
| Equal, p = 4, 5, 6 | [52901, s, d, K, p] |
| Optimised, all four budgets | [52902, s, d, K, p] |

Optimised classification uses the displayed ten-plane Table 9 fractions
[0.96974, 0.03026] or [0.96878, 0.03023, 0.00098], each divided by its
sum, at all budgets. These are not the full-precision MVM coefficients.
Equal and optimised draws are separate streams. For each batch and layer
the simulation samples all Poisson counts before Gaussian read noise.

`classifier_runs.csv` contains 180 replayed runs, including the integer
sequence, actual fractions and metrics. In `classifier_summary.csv`,
accuracy and floating-point label agreement are percentages. Logit RMSE
is computed over all examples and classes **within each run**, then
averaged across nine runs, not pooled across runs. Peak is the maximum
expected count before sampling across all detectors, inputs and runs.

## Original records versus replay

`table14_recorded.csv` transcribes the numeric console output, not the
per-run replay. The first run stopped on a memory allocation after 19
conditions. A separate high-budget run repeated the one-correction
optimised case and completed the two-correction case. The latter did
not print a peak, so the historical peak cell is blank. The replay
computes it. The original console displayed accuracy and agreement to
three decimals, logit RMSE to five and peak to three significant figures.
The integration tests compare at those precisions and check the 18
individual high-budget optimised accuracies from the second run.
The summary and per-run CSVs retain unrounded values. `table14_display.csv`
separately renders the SI values: logit RMSE was rounded to five places on
the console, then transcribed to four places (half up). Two entries differ
from direct rounding to four places:

| Two corrections | Replay | Console | SI | Direct to four places |
|---|---:|---:|---:|---:|
| 10^5, optimised | 1.4248497402 | 1.42485 | 1.4249 | 1.4248 |
| 10^8, equal | 0.0764458260 | 0.07645 | 0.0765 | 0.0764 |

Use the unrounded summary for analysis and the display export only for
comparison with the printed table.
