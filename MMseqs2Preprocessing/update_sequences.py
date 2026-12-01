"""Replace the BLAST-hit sequences in clusters.json with full UniProt sequences.

clusters.json stores, for many `regular` items, only the aligned region of the
BLAST hit. This script looks every item up by accession in
full_sequences.json and fragment_sequences.json and writes a new file with the
complete sequence. The ProtT5 `embedding` is dropped: it was computed from the
old sequences and the baseline model does not use it. The original
clusters.json is left untouched.

Added fields per item:
- `is_fragment`: UniProt itself only has a fragment for this accession.
- `sequence_updated`: the sequence was replaced.
- `old_sequence_length`: length of the replaced sequence (only when updated).
"""

import argparse
import json
from collections import Counter
from pathlib import Path

DATASET = Path(__file__).resolve().parents[1] / "dataset"


def load_sequences(path):
    with open(path, encoding="utf-8") as file:
        return {entry["id"]: entry["sequence"] for entry in json.load(file)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clusters", type=Path, default=DATASET / "clusters.json")
    parser.add_argument("--full", type=Path, default=DATASET / "full_sequences.json")
    parser.add_argument("--fragments", type=Path, default=DATASET / "fragment_sequences.json")
    parser.add_argument("--output", type=Path, default=DATASET / "clusters_Hong.json")
    args = parser.parse_args()

    if args.output.resolve() == args.clusters.resolve():
        raise SystemExit("Refusing to overwrite the input clusters file.")

    full = load_sequences(args.full)
    fragments = load_sequences(args.fragments)
    overlap = full.keys() & fragments.keys()
    if overlap:
        raise ValueError(f"Accessions in both full and fragment files: {sorted(overlap)[:5]}")
    reference = {**full, **fragments}

    with open(args.clusters, encoding="utf-8") as file:
        clusters = json.load(file)

    stats = Counter()
    missing = []
    for cluster in clusters:
        for item in cluster["items"]:
            accession = item["accession"]
            if accession not in reference:
                missing.append(accession)
                continue
            new_sequence = reference[accession]
            old_sequence = item["sequence"]
            if new_sequence != old_sequence and old_sequence not in new_sequence:
                raise ValueError(f"{accession}: stored sequence is not a substring of the full sequence")

            item.pop("embedding", None)
            item["is_fragment"] = accession in fragments
            item["sequence_updated"] = new_sequence != old_sequence
            if item["sequence_updated"]:
                item["old_sequence_length"] = len(old_sequence)
                item["sequence"] = new_sequence
            stats["fragment" if item["is_fragment"] else "full", item["sequence_updated"]] += 1

    if missing:
        raise ValueError(f"{len(missing)} accessions have no reference sequence, e.g. {missing[:5]}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pending = args.output.with_suffix(".json.tmp")
    with pending.open("w", encoding="utf-8") as file:
        json.dump(clusters, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")
    pending.replace(args.output)

    total = sum(stats.values())
    updated = stats["full", True] + stats["fragment", True]
    print(f"Wrote {len(clusters)} clusters with {total} items to {args.output}")
    print(f"  full-length, unchanged : {stats['full', False]}")
    print(f"  full-length, updated   : {stats['full', True]}")
    print(f"  fragment, unchanged    : {stats['fragment', False]}")
    print(f"  fragment, updated      : {stats['fragment', True]}")
    print(f"{updated} items have sequence_updated=true; embeddings were dropped.")


if __name__ == "__main__":
    main()
