"""Balanced GENCODE 2-way pairs, UniProt homology filter, and merged 5-fold split.

Reads `gencode_all_pseudogenes_clean.csv` and `gencode_pseudogenes_clean_truncated.csv`
from git branch `origin/gencode` (or CLI paths), selects 1 representative pseudogene
per unique parent protein, and writes:
- dataset/gencode_2way.tsv: all balanced pairs (used by `--dataset merged`)
- dataset/gencode.tsv: pairs with no UniProt homolog (used by `--augment gencode`)
- dataset/embeddings/gencode_2way/ and dataset/embeddings/gencode/
- dataset/split_merged.tsv and dataset/identity_merged.tsv
"""

import csv
import io
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

import augment
import data
import embed
import identity

BRANCH = "origin/gencode"
ALL_CSV = "gencode_all_pseudogenes_clean.csv"
TRUNC_CSV = "gencode_pseudogenes_clean_truncated.csv"
GENCODE_AUG = data.DATASET / "gencode.tsv"
EMB_2WAY = embed.EMBEDDINGS / "gencode_2way"
EMB_AUG = embed.EMBEDDINGS / "gencode"
MERGED_COLS = ("id", "label", "source", "family", "group", "fold")


def read_csv(name, path=None):
    if path is not None:
        return list(csv.DictReader(Path(path).open()))
    text = subprocess.check_output(["git", "show", f"{BRANCH}:{name}"], text=True)
    return list(csv.DictReader(io.StringIO(text)))


def select_pairs(all_rows, trunc_rows):
    """One longest (tie-break: highest identity, id) pseudogene per unique parent."""
    meta = {row["pseudogene_id"]: row for row in trunc_rows}
    by_parent = defaultdict(list)
    for row in all_rows:
        if row["source"] != "gencode_2way":
            continue
        m = meta[row["pseudogene_id"]]
        by_parent[row["parent_id"]].append((row, float(m["identity"])))

    items, identities = [], {}
    for p, parent_id in enumerate(sorted(by_parent)):
        row, ident = max(
            by_parent[parent_id],
            key=lambda x: (len(x[0]["seq_truncated"]), x[1], x[0]["pseudogene_id"]),
        )
        pg_id, par_id = 10001 + 2 * p, 10002 + 2 * p
        pg_seq = "".join(row["seq_truncated"].split()).upper()
        par_seq = "".join(row["parent_seq"].split()).upper()
        pct = round(ident * 100, 2)
        items.append({"id": pg_id, "label": 1, "pair": parent_id, "sequence": pg_seq})
        items.append({"id": par_id, "label": 0, "pair": parent_id, "sequence": par_seq})
        identities |= {pg_id: pct, par_id: pct}
    return items, identities


def slice_embeddings(src_dir, dst_dir, items, kept_ids):
    """Build embeddings dir for kept_ids by slicing src_dir without re-running T5."""
    ids = np.load(src_dir / "ids.npy")
    mean = np.load(src_dir / "mean.npy")
    residues = np.load(src_dir / "residues.npy", mmap_mode="r")
    assert ids.tolist() == [item["id"] for item in items]

    keep_idx, spans, offset = [], [], 0
    for k, item in enumerate(items):
        length = len(item["sequence"])
        if item["id"] in kept_ids:
            keep_idx.append(k)
            spans.append((offset, offset + length))
        offset += length

    dst_dir.mkdir(parents=True, exist_ok=True)
    total = sum(end - start for start, end in spans)
    out = np.lib.format.open_memmap(
        dst_dir / "residues.npy", "w+", np.float16, (total, embed.DIM)
    )
    pos = 0
    for start, end in spans:
        out[pos : pos + (end - start)] = residues[start:end]
        pos += end - start
    out.flush()
    np.save(dst_dir / "mean.npy", mean[keep_idx])
    np.save(dst_dir / "ids.npy", ids[keep_idx])


def merged_links(item):
    """Grouping keys that must stay within one fold across UniProt and GENCODE."""
    if item["source"] == "uniprot":
        links = {"pair": ("uniprot", (item["id"] + 1) // 2),
                 "cluster": item["cluster"]}
    else:
        links = {"pair": ("gencode", item["pair"])}
    return links | {"family": item["family"], "sequence": item["sequence"]}


def build_merged_split(items, gc_identities):
    root = list(range(len(items)))

    def find(k):
        while root[k] != k:
            root[k] = k = root[root[k]]
        return k

    family = data.families(items, data.MMSEQS_DIR / "merged")
    first = {}
    for k, item in enumerate(items):
        item["family"] = family[item["id"]]
        for key in merged_links(item).items():
            root[find(k)] = find(first.setdefault(key, k))
    groups = np.unique([find(k) for k in range(len(items))], return_inverse=True)[1]
    labels = [item["label"] for item in items]
    kfold = StratifiedGroupKFold(data.FOLDS, shuffle=True, random_state=data.SEED)
    for fold, (_, test) in enumerate(kfold.split(items, labels, groups)):
        for k in test:
            items[k].update(group=int(groups[k]), fold=fold)

    with data.SPLIT_MERGED.open("w", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(MERGED_COLS)
        writer.writerows([item[c] for c in MERGED_COLS] for item in items)

    with identity.IDENTITY.open() as file:
        rows = csv.DictReader(file, delimiter="\t")
        u_id = {int(r["id"]): float(r["identity"]) for r in rows}
    merged_id = u_id | gc_identities
    with data.IDENTITY_MERGED.open("w", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(("id", "identity"))
        writer.writerows(sorted(merged_id.items()))

    sizes = np.bincount([item["group"] for item in items])
    print(f"merged: {len(items)} items, {len(sizes)} groups, "
          f"largest {sizes.max()} ({sizes.max() / len(items):.1%})")
    group_sources = defaultdict(set)
    for item in items:
        group_sources[item["group"]].add(item["source"])
    mixed = sum(len(s) > 1 for s in group_sources.values())
    print(f"groups containing both uniprot and gencode: {mixed}")
    for fold in range(data.FOLDS):
        sub = [i for i in items if i["fold"] == fold]
        pos = sum(i["label"] for i in sub)
        nu = sum(i["source"] == "uniprot" for i in sub)
        print(f"fold {fold}: {pos} pos, {len(sub) - pos} neg "
              f"(uniprot {nu}, gencode {len(sub) - nu})")
    for kind in ("pair", "cluster", "family", "sequence"):
        folds = defaultdict(set)
        for item in items:
            key = merged_links(item).get(kind)
            if key is not None:
                folds[key].add(item["fold"])
        crossing = sum(len(f) > 1 for f in folds.values())
        print(f"{kind}: {len(folds)} keys, {crossing} crossing folds")
        assert crossing == 0, f"{crossing} {kind} keys crossed folds"


def main(all_path=None, trunc_path=None):
    items_2way, identities = select_pairs(
        read_csv(ALL_CSV, all_path), read_csv(TRUNC_CSV, trunc_path)
    )
    print(f"gencode_2way: {len(items_2way) // 2} pairs ({len(items_2way)} items)")
    with data.GENCODE_2WAY.open("w", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(("id", "label", "pair", "identity", "sequence"))
        for item in items_2way:
            writer.writerow((item["id"], item["label"], item["pair"],
                             identities[item["id"]], item["sequence"]))

    linked = augment.homologous(items_2way, "gencode")
    kept = [
        items_2way[k : k + 2]
        for k in range(0, len(items_2way), 2)
        if not linked & {str(items_2way[k]["id"]), str(items_2way[k + 1]["id"])}
    ]
    kept_items = [item for pair in kept for item in pair]
    kept_ids = {item["id"] for item in kept_items}
    print(f"gencode aug: {len(kept)}/{len(items_2way) // 2} non-homologous pairs kept")
    with GENCODE_AUG.open("w", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(("id", "label", "sequence"))
        writer.writerows((i["id"], i["label"], i["sequence"]) for i in kept_items)

    expected_ids = [item["id"] for item in items_2way]
    ids_path = EMB_2WAY / "ids.npy"
    if not ids_path.exists() or np.load(ids_path).tolist() != expected_ids:
        embed.main(items_2way, EMB_2WAY)
    embed.read(EMB_2WAY, items_2way)
    slice_embeddings(EMB_2WAY, EMB_AUG, items_2way, kept_ids)
    embed.read(EMB_AUG, kept_items)
    print(f"embeddings verified: {EMB_2WAY} and {EMB_AUG}")

    build_merged_split(data.load_items() + data.load_gencode(), identities)


if __name__ == "__main__":
    main(*sys.argv[1:3])
