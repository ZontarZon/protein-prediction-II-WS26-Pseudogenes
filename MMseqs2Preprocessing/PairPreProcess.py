
from pathlib import Path
import json
from glob import glob
from random import sample, choice
from copy import deepcopy

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

INPUT_DIR = Path("./blast_results/")
REAL_GENES = Path("./realgenes.json")
GENERATED = 10


def permut(seq, n_mutations=0.5):
    if n_mutations <= 0: return seq
    n_mutations = int(len(seq) * max(min(n_mutations, 1.0), 0.0))

    residues = list(seq)
    eligible = [ index for index, residue in enumerate(seq) if residue in AMINO_ACIDS ]

    for index in sample(eligible, n_mutations):
        replacements = AMINO_ACIDS.replace(residues[index], "")
        residues[index] = choice(replacements)

    return "".join(residues)

def main():
    in_files = glob(str(INPUT_DIR / "*.json"))
    print(INPUT_DIR)
    outputs = []
    used_seq_id = set()
    for path in in_files:
        with open(path, "r") as file:
            data = json.load(file)
            totals = data["SequenceSimilaritySearchResult"]["hits"]["total"]
            if not totals:
                continue
            if data["Header"]["parameters"]["sequences"]["total"] == 0:
                raise ValueError(f"Did not have input sequence: {path}")
            psudogene_id = data["Header"]["parameters"]["sequences"]["sequence"][0]["name"].split("|")[2]
            hits = data["SequenceSimilaritySearchResult"]["hits"]["hit"]
            top_one = {}
            psudogen = {}
            score = 0
            for hit in hits:
                if hit["id"] == psudogene_id:
                    psudogen = hit
                    psudogen["tag"] = "pseudogene"
                    continue

                desc = hit["description"]

                if " PE=5 " in desc or " PE=4 " in desc or " PE=3 " in desc:
                    continue

                if hit["alignments"]["total"] >= 1 and hit["alignments"]["alignment"][0]["score"] > score:
                    score = hit["alignments"]["alignment"][0]["score"]
                    top_one = hit
                    top_one["tag"] = "regular"
        if top_one and psudogen:
            outputs.append({"psudo": psudogen, "real":top_one})
            used_seq_id.add(top_one["id"])
            used_seq_id.add(psudogen["id"])

    count = len(outputs)*4
    with open(REAL_GENES, "r") as file:
        real_json = json.load(file)
        for seq in real_json:
            if seq["id"] in used_seq_id:
                continue
            if count > 0:

                sequence = seq["alignments"]["alignment"][0]["matchSeq"]["text"]
                cpy = deepcopy(seq)
                cpy["alignments"]["alignment"][0]["matchSeq"]["text"] = permut(sequence, 0.2)
                cpy["id"] = seq["id"] + "_GEN"
                cpy["tag"] = "pseudogene"
                seq["tag"] = "regular"

                outputs.append({"psudo_gen": cpy, "real_gen":seq})
                count -= 1
            else:
                break
        
    print(f"Found: {len(outputs)}")
    with open("./PairPreProcess_out.json", "w") as file:
        json.dump(outputs, file, indent=4)




if __name__=="__main__":
    main()