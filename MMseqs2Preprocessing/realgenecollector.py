import json
from glob import glob


if __name__ == "__main__":

    x = glob("./blast_results/*.json")

    non_psudo = {}

    for e in x:
        print(e)
        with open(e, "r") as file:
            data = json.load(file)
            if data["SequenceSimilaritySearchResult"]["hits"]["total"] == 0:
                continue
            for hit in data["SequenceSimilaritySearchResult"]["hits"]["hit"]:
                id = hit["id"]
                desc: str = hit["description"]
                real = " PE=1 " in desc or " PE=2 " in desc
                if real and id not in non_psudo:
                    non_psudo[id] = hit

    with open("./realgenes.json", "w") as out:
        json.dump([e for e in non_psudo.values()], out, indent=4)

