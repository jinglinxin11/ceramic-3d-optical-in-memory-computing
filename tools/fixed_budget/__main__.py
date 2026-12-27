"""Write simulations as CSV files; never use reference results as inputs."""

import argparse
import csv
import math
from pathlib import Path

REFERENCE = Path(__file__).resolve().parents[2] / "examples" / "fixed_budget"


def verify(path):
    with (
        path.open(encoding="utf-8", newline="") as src,
        (REFERENCE / path.name).open(encoding="utf-8", newline="") as ref,
    ):
        for line, (got, want) in enumerate(zip(csv.reader(src), csv.reader(ref), strict=True), 1):
            for value, expected in zip(got, want, strict=True):
                if value == expected:
                    continue
                try:
                    close = math.isclose(
                        float(value), float(expected), rel_tol=1e-10, abs_tol=1e-14
                    )
                except ValueError:
                    close = False
                if not close:
                    raise ValueError(f"{path.name}:{line}: {value!r} != {expected!r}")
    print(f"Verified {path.name}", flush=True)


def writer(output, check):
    def save(name, rows):
        rows = iter(rows)
        first = next(rows)
        with (output / (name + ".csv")).open("x", encoding="utf-8", newline="") as out:
            csv_writer = csv.DictWriter(out, fieldnames=list(first), lineterminator="\n")
            csv_writer.writeheader()
            csv_writer.writerow(first)
            csv_writer.writerows(rows)
        if check:
            verify(output / (name + ".csv"))

    return save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["mvm", "sensitivity", "mnist", "classifier", "all"])
    parser.add_argument("--data", type=Path, default=Path("data/MNIST/raw"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Compare generated rows with the checked-in source data",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    save = writer(args.output, args.verify)

    if args.experiment in ("all", "mvm"):
        from .mvm import simulate

        simulate(save)
    if args.experiment in ("all", "sensitivity"):
        from .sensitivity import simulate

        simulate(save)
    if args.experiment in ("all", "mnist"):
        from .mnist import simulate, torch

        torch.set_num_threads(3)
        simulate(args.data, save)
    if args.experiment in ("all", "classifier"):
        from .classifier import simulate
        from .mnist import torch

        torch.set_num_threads(4)
        simulate(args.data, save)


if __name__ == "__main__":
    main()
