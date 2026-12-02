"""Items, homology groups and the grouped, label-stratified folds of all models."""

import csv
import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
CLUSTERS = DATASET / "clusters_Hong.json"
SPLIT = DATASET / "split.tsv"
MMSEQS_DIR = DATASET / "mmseqs"
MMSEQS = os.environ.get("MMSEQS", "mmseqs")
FOLDS = 5
SEED = 0
COLUMNS = ("id", "label", "family", "group", "fold")


def load_items():
    """Items ordered by id; annotation fields never leave this function."""
    items = (
        {
            "id": item["id"],
            "sequence": item["sequence"],
            "label": int(item["tag"] == "pseudogene"),
            "cluster": cluster["cluster_id"],
        }
        for cluster in json.loads(CLUSTERS.read_text())
        for item in cluster["items"]
    )
    return sorted(items, key=lambda item: item["id"])


def families(items):
    """MMseqs2 clusters of the full-length sequences as id -> representative id."""
    table = MMSEQS_DIR / "full_cluster.tsv"
    if not table.exists():
        MMSEQS_DIR.mkdir(exist_ok=True)
        fasta = MMSEQS_DIR / "full.fasta"
        fasta.write_text("".join(f">{i['id']}\n{i['sequence']}\n" for i in items))
        prefix, tmp = MMSEQS_DIR / "full", MMSEQS_DIR / "tmp"
        command = [MMSEQS, "easy-cluster", fasta, prefix, tmp]
        options = ["--min-seq-id", "0.5", "-c", "0.8", "--cov-mode", "0", "-v", "1"]
        subprocess.run(command + options, check=True)
    with table.open() as file:
        rows = csv.reader(file, delimiter="\t")
        return {int(member): int(representative) for representative, member in rows}


def links(item):
    """Keys whose items must share a fold: pseudogene-parent pair and families."""
    pair = (item["id"] + 1) // 2
    return {"pair": pair, "cluster": item["cluster"], "family": item["family"],
            "sequence": item["sequence"]}


def build_split(items):
    root = list(range(len(items)))

    def find(k):
        while root[k] != k:
            root[k] = k = root[root[k]]
        return k

    family, first = families(items), {}
    for k, item in enumerate(items):
        item["family"] = family[item["id"]]
        for key in links(item).items():
            root[find(k)] = find(first.setdefault(key, k))
    groups = np.unique([find(k) for k in range(len(items))], return_inverse=True)[1]
    labels = [item["label"] for item in items]
    kfold = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=SEED)
    for fold, (_, test) in enumerate(kfold.split(items, labels, groups)):
        for k in test:
            items[k].update(group=int(groups[k]), fold=fold)
    with SPLIT.open("w", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(COLUMNS)
        writer.writerows([item[column] for column in COLUMNS] for item in items)


def load():
    """Items with family, group and fold; builds the split file on first use."""
    items = load_items()
    if not SPLIT.exists():
        build_split(items)
    with SPLIT.open() as file:
        rows = csv.DictReader(file, delimiter="\t")
        for item, row in zip(items, rows, strict=True):
            assert int(row["id"]) == item["id"]
            item.update({column: int(row[column]) for column in COLUMNS[2:]})
    return items


def split(items, k):
    """Train, validation and test indices for test fold k; fold k + 1 validates."""
    fold = np.array([item["fold"] for item in items])
    val = (k + 1) % FOLDS
    masks = ~np.isin(fold, (k, val)), fold == val, fold == k
    return [np.flatnonzero(mask) for mask in masks]


if __name__ == "__main__":
    build_split(load_items())
    items = load()
    sizes = np.bincount([item["group"] for item in items])
    print(f"{len(items)} items, {len(sizes)} groups, largest group {sizes.max()}")
    for fold in range(FOLDS):
        labels = [item["label"] for item in items if item["fold"] == fold]
        print(f"fold {fold}: {sum(labels)} pseudogene, {labels.count(0)} regular")
    for kind in links(items[0]):
        folds = defaultdict(set)
        for item in items:
            folds[links(item)[kind]].add(item["fold"])
        crossing = sum(len(f) > 1 for f in folds.values())
        print(f"{kind}: {len(folds)} keys, {crossing} crossing folds")
