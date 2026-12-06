
from pathlib import Path
import json
from glob import glob


INPUT_DIR = Path("./blast_results/")


def main():
    in_files = glob(str(INPUT_DIR / "*.json"))
    print(INPUT_DIR)
    outputs = []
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
                    continue

                desc = hit["description"]

                if " PE=5 " in desc or " PE=4 " in desc or " PE=3 " in desc:
                    continue

                if hit["alignments"]["total"] >= 1 and hit["alignments"]["alignment"][0]["score"] > score:
                    score = hit["alignments"]["alignment"][0]["score"]
                    top_one = hit
        if top_one and psudogen:
            outputs.append({"psudo": psudogen, "real":top_one})
    print(f"Found: {len(outputs)}")
    with open("./PairPreProcess_out.json", "w") as file:
        json.dump(outputs, file, indent=4)




if __name__=="__main__":
    main()