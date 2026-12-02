"""Comparison of all complete runs with group-bootstrap CIs and identity bins."""

import argparse
import csv
from functools import cache
from pathlib import Path

import numpy as np

import data
import identity
from run import METRICS

BINS = {"<50": (0, 50), "50–80": (50, 80), "80–95": (80, 95), "≥95": (95, 101)}


def read(path):
    with path.open() as file:
        return list(csv.DictReader(file, delimiter="\t"))


def runs(results, ids):
    """Per-seed probabilities (seeds, items) of every run that predicted every item."""
    for path in sorted(results.glob("*.predictions.tsv")):
        rows = read(path)
        seeds = sorted({int(row["seed"]) for row in rows})
        prob = np.full((len(seeds), len(ids)), np.nan)
        for row in rows:
            prob[seeds.index(int(row["seed"])), ids[int(row["id"])]] = row["prob"]
        if np.isnan(prob).any():
            print(f"skipping incomplete run {path.name}")
        else:
            yield path.name.removesuffix(".predictions.tsv"), prob


def interval(values):
    """Point estimate (first value) with the 95% interval of the bootstrap values."""
    low, high = np.percentile(values[1:], [2.5, 97.5])
    return f"{values[0]:.3f} [{low:.3f}, {high:.3f}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=data.ROOT / "results")
    parser.add_argument("--references", nargs="+", default=["plm-mlp", "length-logreg"])
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()

    items = data.load()
    y = np.array([item["label"] for item in items])
    groups = np.array([item["group"] for item in items])
    pid = {int(row["id"]): float(row["identity"]) for row in read(identity.IDENTITY)}
    pid = np.array([pid[item["id"]] for item in items])
    prob = dict(runs(args.results, {item["id"]: k for k, item in enumerate(items)}))
    count = groups.max() + 1
    draws = np.random.default_rng(0).integers(count, size=(args.bootstrap, count))
    weights = [None] + [np.bincount(draw, minlength=count)[groups] for draw in draws]
    bins = {b: (pid >= low) & (pid < high) for b, (low, high) in BINS.items()}
    subsets = {"all": np.ones(len(y), bool), **bins}

    @cache
    def scores(name, metric, subset="all"):
        """Seed-averaged metric on the items, then on each group resample."""
        m, p = subsets[subset], prob[name][:, subsets[subset]]
        return np.array([
            np.mean([METRICS[metric](y[m], s, None if w is None else w[m]) for s in p])
            for w in weights
        ])

    def delta(name, reference, subset="all"):
        if name == reference:
            return "–"
        values = scores(name, "auroc", subset) - scores(reference, "auroc", subset)
        return interval(values)

    def row(*cells):
        return "| " + " | ".join(cells) + " |"

    seeds = len(next(iter(prob.values())))
    header = "\n".join([
        row("model", *(f"{b} (n={m.sum() // 2} pairs)" for b, m in bins.items())),
        row(*["---"] * (len(bins) + 1)),
    ])
    limitations = (data.ROOT / "README.md").read_text().split("## Limitations")[1]
    lines = [
        "# Model comparison", "",
        f"{len(y)} items in {count} homology groups, {data.FOLDS} grouped folds, "
        f"{seeds} seeds. Metrics on the pooled out-of-fold predictions, averaged over "
        f"seeds, with 95% CIs from {args.bootstrap} bootstrap resamples of groups. "
        "ΔAUROC is the paired difference to the named run on the same resamples.", "",
        row("model", *METRICS, *(f"ΔAUROC vs {r}" for r in args.references)),
        row(*["---"] * (len(METRICS) + len(args.references) + 1)),
        *(row(name, *(interval(scores(name, m)) for m in METRICS),
              *(delta(name, r) for r in args.references)) for name in prob),
        "", "## AUROC by identity of pseudogene to parent (BLAST, %)", "", header,
        *(row(name, *(interval(scores(name, "auroc", b)) for b in bins))
          for name in prob),
        *(line for r in args.references for line in (
            "", f"### Paired ΔAUROC vs {r} by identity", "", header,
            *(row(name, *(delta(name, r, b) for b in bins)) for name in prob))),
        "", "## Limitations" + limitations,
    ]
    summary = "\n".join(lines)
    (args.results / "summary.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
