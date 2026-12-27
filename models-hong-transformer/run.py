"""Train and evaluate one model configuration on the shared folds and seeds."""

import argparse
import csv
import time
from itertools import product
from pathlib import Path

import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, matthews_corrcoef, roc_auc_score

import augment
import data
import embed
import features
import models

DEVICE = "cuda"
METRICS = {
    "accuracy": lambda y, p, w=None: accuracy_score(y, p > 0.5, sample_weight=w),
    "auroc": lambda y, p, w=None: roc_auc_score(y, p, sample_weight=w),
    "mcc": lambda y, p, w=None: matthews_corrcoef(y, p > 0.5, sample_weight=w),
}


def inputs(branch, items):
    """Vector input, concatenated per-residue input, its lengths and meta features."""
    sequences = [item["sequence"] for item in items]
    meta = features.features(sequences)
    if branch == "plm":
        return *embed.load(items), list(map(len, sequences)), meta
    columns, view = features.BRANCHES[branch]
    residues = list(map(view, sequences))
    return meta[:, columns], features.tokens(residues), list(map(len, residues)), meta


def standardize(x, train):
    x = torch.as_tensor(x, device=DEVICE)
    return (x - x[train].mean(0)) / (x[train].std(0) + 1e-6)


@torch.no_grad()
def predict(model, batch, idx, size):
    model.eval()
    return torch.cat([model(*batch(b)) for b in idx.split(size)])


def fit(model, batch, labels, train, val, args):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    best, wait, y = 0.0, 0, labels[val].cpu().numpy()
    for epoch in range(args.epochs):
        model.train()
        for idx in train[torch.randperm(len(train), device=DEVICE)].split(args.batch):
            logits = model(*batch(idx, True))
            loss = F.binary_cross_entropy_with_logits(logits, labels[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        score = roc_auc_score(y, predict(model, batch, val, 4 * args.batch).cpu())
        if score >= best:
            best, wait = score, 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif (wait := wait + 1) == args.patience:
            break
    model.load_state_dict(state)
    return epoch + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("uniprot", "merged"), default="uniprot")
    parser.add_argument("--branch", choices=(*features.BRANCHES, "plm"), default="meta")
    parser.add_argument("--model", choices=models.NAMES, default="mlp")
    parser.add_argument("--fuse", action="store_true", help="add meta features to head")
    parser.add_argument(
        "--augment", nargs="?", const="synthetic", default=None,
        help="add extra training TSV (default: synthetic)",
    )
    parser.add_argument("--folds", type=int, default=data.FOLDS, help="test folds run")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out", type=Path, default=data.ROOT / "results")
    args = parser.parse_args()
    if args.dataset == "merged" and args.augment == "gencode":
        raise SystemExit("gencode is already part of --dataset merged")
    name = f"{args.branch}-{args.model}" + "-fuse" * args.fuse

    items = data.load(args.dataset)
    if args.augment:
        items += augment.load(args.augment)
    vec, flat, lengths, meta = inputs(args.branch, items)
    sequence = args.model in models.SEQUENCE
    flat = torch.tensor(flat, device=DEVICE) if sequence else None
    labels = torch.tensor([item["label"] for item in items], device=DEVICE).float()
    lengths = torch.tensor(lengths, device=DEVICE)
    offsets = lengths.cumsum(0) - lengths
    position = torch.arange(features.MAX_LEN, device=DEVICE)

    args.out.mkdir(parents=True, exist_ok=True)
    predictions, metrics = [], []
    for seed, k in product(range(args.seeds), range(args.folds)):
        started = time.time()
        split = data.split(items, k)
        train, val, test = (torch.as_tensor(i, device=DEVICE) for i in split)
        vec_k, meta_k = standardize(vec, train), standardize(meta, train)

        def batch(idx, crop=False):
            extra = meta_k[idx] if args.fuse else None
            if not sequence:
                return vec_k[idx], None, extra
            n, start = lengths[idx], offsets[idx]
            if crop:
                room = (n - features.MAX_LEN + 1).clamp(min=1)
                start = start + (torch.rand(len(idx), device=DEVICE) * room).long()
            index = (start[:, None] + position).clamp(max=len(flat) - 1)
            return flat[index], position < n[:, None], extra

        torch.manual_seed(seed)
        extra = meta.shape[1] * args.fuse
        model = models.build(args.model, args.branch, vec.shape[1], extra).to(DEVICE)
        epochs = fit(model, batch, labels, train, val, args)
        prob = predict(model, batch, test, 4 * args.batch).sigmoid().cpu().numpy()
        y = labels[test].cpu().numpy()
        scores = {metric: round(f(y, prob), 4) for metric, f in METRICS.items()}
        seconds = round(time.time() - started, 1)
        report = ", ".join(f"{metric} {value:.3f}" for metric, value in scores.items())
        line = f"{name} seed {seed} fold {k}: {epochs} epochs, {report} ({seconds} s)"
        print(line, flush=True)
        metrics.append((seed, k, epochs, *scores.values(), seconds))
        ids = [items[i]["id"] for i in split[2]]
        n = len(ids)
        predictions += zip([seed] * n, [k] * n, ids, y.astype(int), prob.round(5))

    for suffix, header, rows in (
        ("metrics", ("seed", "fold", "epochs", *METRICS, "seconds"), metrics),
        ("predictions", ("seed", "fold", "id", "label", "prob"), predictions),
    ):
        with (args.out / f"{name}.{suffix}.tsv").open("w", newline="") as file:
            writer = csv.writer(file, delimiter="\t")
            writer.writerow(header)
            writer.writerows(rows)


if __name__ == "__main__":
    main()
