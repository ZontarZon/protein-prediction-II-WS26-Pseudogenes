"""Percent identity of each pseudogene to its parent from the BLAST pairing hit.

Both items of a pair get the value. Reads the BLAST XML of the preprocessing step once
and writes dataset/identity.tsv, which report.py uses for the identity bins.
"""

import csv
import json
import sys
from pathlib import Path
from xml.etree import ElementTree

import data

BLAST_DIR = data.ROOT.parent / "MMseqs2Preprocessing" / "blast_results"
IDENTITY = data.DATASET / "identity.tsv"
NS = {"": "http://www.ebi.ac.uk/schema"}


def main(blast_dir):
    clusters = json.loads(data.CLUSTERS.read_text())
    items = sorted((i for c in clusters for i in c["items"]), key=lambda i: i["id"])
    pairs = {q["fasta_id"]: (q, p) for q, p in zip(*[iter(items)] * 2)}
    identity = {}
    for path in sorted(blast_dir.glob("*.xml")):
        result = ElementTree.parse(path)
        name = result.find("Header/parameters/sequences/sequence", NS).attrib["name"]
        if name not in pairs:
            continue
        query, parent = pairs[name]
        hits = result.findall("SequenceSimilaritySearchResult/hits/hit", NS)
        alignment = max(
            (a for h in hits if h.attrib["ac"] == parent["accession"]
             for a in h.findall("alignments/alignment", NS)),
            key=lambda a: int(a.findtext("score", namespaces=NS)),
        )
        value = float(alignment.findtext("identity", namespaces=NS))
        identity |= {query["id"]: value, parent["id"]: value}
    assert len(identity) == len(items), f"{len(items) - len(identity)} items lack a hit"
    with IDENTITY.open("w", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(("id", "identity"))
        writer.writerows(sorted(identity.items()))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else BLAST_DIR)
