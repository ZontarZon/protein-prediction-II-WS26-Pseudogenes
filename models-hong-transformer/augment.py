"""Synthetic pseudogene–parent pairs as extra training items (`run.py --augment`).

Each generated pair of `MMseqs2Preprocessing/PairPreProcess.py` is a functional protein
(label 0) and its copy with random substitutions (label 1). Pairs with an item that
matches a real item (≥50% identity over ≥80% of the synthetic sequence) are dropped,
so every kept pair can train on every fold. Writes dataset/synthetic.tsv and the
ProtT5 embeddings of its items.
"""

import csv
import json
import subprocess
import sys
from pathlib import Path

import data
import embed

SYNTHETIC = data.DATASET / "synthetic.tsv"
EMBEDDINGS = embed.EMBEDDINGS / "synthetic"
COLUMNS = ("id", "label", "sequence")


def pairs(path):
    """(functional, mutant) items of the generated pairs."""

    def item(hit, label):
        text = hit["alignments"]["alignment"][0]["matchSeq"]["text"]
        return {"id": hit["id"], "label": label, "sequence": text.replace("-", "")}

    generated = json.loads(path.read_text())
    return [(item(p["real_gen"], 0), item(p["psudo_gen"], 1)) for p in generated
            if "real_gen" in p]


def homologous(items, name="synthetic"):
    """Ids of the items that match a real item."""
    directory = data.MMSEQS_DIR / name
    directory.mkdir(parents=True, exist_ok=True)
    for kind, fasta in (("real", data.load_items()), (name, items)):
        text = "".join(f">{i['id']}\n{i['sequence']}\n" for i in fasta)
        (directory / f"{kind}.fasta").write_text(text)
    hits = directory / "hits.m8"
    command = [data.MMSEQS, "easy-search", directory / f"{name}.fasta",
               directory / "real.fasta", hits, directory / "tmp"]
    options = ["--min-seq-id", "0.5", "-c", "0.8", "--cov-mode", "2", "-v", "1"]
    subprocess.run(command + options, check=True)
    return {line.split("\t")[0] for line in hits.open()}


def load(name="synthetic"):
    """Extra training items; fold -1 is never a validation or test fold."""
    path = data.DATASET / f"{name}.tsv"
    extra = {"fold": -1, "embeddings": embed.EMBEDDINGS / name}
    with path.open() as file:
        rows = csv.DictReader(file, delimiter="\t")
        return [
            {
                "id": int(row["id"]) if row["id"].isdigit() else row["id"],
                "label": int(row["label"]),
                "sequence": row["sequence"],
                **extra,
            }
            for row in rows
        ]


def main(path):
    generated = pairs(path)
    linked = homologous([item for pair in generated for item in pair])
    kept = [pair for pair in generated if not linked & {item["id"] for item in pair}]
    items = [item for pair in kept for item in pair]
    print(f"{len(generated)} pairs, {len(kept)} without a real homolog kept")
    with SYNTHETIC.open("w", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(COLUMNS)
        writer.writerows([item[column] for column in COLUMNS] for item in items)
    embed.main(items, EMBEDDINGS)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
