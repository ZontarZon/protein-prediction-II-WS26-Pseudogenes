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
COMPARED = {"auroc": "AUROC", "accuracy": "accuracy"}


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
    parser.add_argument("--dataset", choices=("uniprot", "merged"), default="uniprot")
    parser.add_argument("--results", type=Path, default=data.ROOT / "results")
    parser.add_argument("--references", nargs="+", default=["plm-mlp", "length-logreg"])
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--baseline", type=Path, help="results to pair each run with")
    args = parser.parse_args()

    items = data.load(args.dataset)
    y = np.array([item["label"] for item in items])
    groups = np.array([item["group"] for item in items])
    sources = np.array([item["source"] for item in items])
    id_path = identity.IDENTITY if args.dataset == "uniprot" else data.IDENTITY_MERGED
    pid = {int(row["id"]): float(row["identity"]) for row in read(id_path)}
    pid = np.array([pid[item["id"]] for item in items])
    index = {item["id"]: k for k, item in enumerate(items)}
    prob = dict(runs(args.results, index))
    names, references, note = list(prob), args.references, ""
    if args.baseline:
        base = args.baseline.name
        prob |= {f"{base}/{name}": p for name, p in runs(args.baseline, index)}
        references = [*references, base]
        note = f" Δ vs {base} is to the same-named run in {base}/."
    count = groups.max() + 1
    draws = np.random.default_rng(0).integers(count, size=(args.bootstrap, count))
    weights = [None] + [np.bincount(draw, minlength=count)[groups] for draw in draws]
    bins = {b: (pid >= low) & (pid < high) for b, (low, high) in BINS.items()}
    src_masks = (
        {s: sources == s for s in ("uniprot", "gencode")}
        if args.dataset == "merged" else {}
    )
    subsets = {"all": np.ones(len(y), bool), **bins, **src_masks}

    @cache
    def scores(name, metric, subset="all"):
        """Seed-averaged metric on the items, then on each group resample."""
        m, p = subsets[subset], prob[name][:, subsets[subset]]
        return np.array([
            np.mean([METRICS[metric](y[m], s, None if w is None else w[m]) for s in p])
            for w in weights
        ])

    def delta(name, reference, metric, subset="all"):
        paired = f"{reference}/{name}"
        reference = paired if paired in prob else reference
        if name == reference or reference not in prob:
            return "–"
        values = scores(name, metric, subset) - scores(reference, metric, subset)
        return interval(values)

    def row(*cells):
        return "| " + " | ".join(cells) + " |"

    seeds = len(next(iter(prob.values())))

    def by_subset(metric, title, heading, label, masks):
        head = "\n".join([
            row("model", *(f"{k} (n={m.sum() // 2} pairs)" for k, m in masks.items())),
            row(*["---"] * (len(masks) + 1)),
        ])
        yield from ("", f"## {heading}", "", head)
        yield from (row(name, *(interval(scores(name, metric, k)) for k in masks))
                    for name in names)
        for r in references:
            yield from ("", f"### Paired Δ{title} vs {r} by {label}", "", head)
            yield from (row(name, *(delta(name, r, metric, k) for k in masks))
                        for name in names)

    def by_identity(metric, title):
        heading = f"{title} by identity of pseudogene to parent (BLAST, %)"
        yield from by_subset(metric, title, heading, "identity", bins)
        if src_masks:
            yield from by_subset(metric, title, f"{title} by source", "source", src_masks)

    compared = [(m, r) for m in COMPARED for r in references]
    limitations = (data.ROOT / "README.md").read_text().split("## Limitations")[1]
    lines = [
        "# Model comparison", "",
        f"{len(y)} items in {count} homology groups, {data.FOLDS} grouped folds, "
        f"{seeds} seeds. Metrics on the pooled out-of-fold predictions, averaged over "
        f"seeds, with 95% CIs from {args.bootstrap} bootstrap resamples of groups. "
        "Accuracy and MCC threshold at 0.5. Δ is the paired difference to the named "
        "run on the same resamples." + note, "",
        row("model", *METRICS, *(f"Δ{COMPARED[m]} vs {r}" for m, r in compared)),
        row(*["---"] * (len(METRICS) + len(compared) + 1)),
        *(row(name, *(interval(scores(name, m)) for m in METRICS),
              *(delta(name, r, m) for m, r in compared)) for name in names),
        *(line for m, title in COMPARED.items() for line in by_identity(m, title)),
        "", "## Limitations" + limitations,
    ]
    summary = "\n".join(lines)
    (args.results / "summary.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
