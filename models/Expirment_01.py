import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from Classefyer import GELUClassefyer
from DataLoader import load_splits

DATA_SET = Path("../dataset/clusters.json")


# labels 0 = Regular
# lables 1 = Pseudo

if __name__ == "__main__":
    ckp = torch.load("./Checkpoints/run-8ywcqhax/epoch-152.pt", weights_only=True)
    model = GELUClassefyer(ckp["embedding_dim"])
    model.load_state_dict(ckp["model_state_dict"])
    model.eval()

    train_set, val_set, test_set = load_splits(DATA_SET, val_fraction=0.15, test_fraction=0.15, seed=42)


    train_batches = DataLoader( train_set, batch_size=1, shuffle=False )

    for e, l in train_batches:
        pred = model(e)
        print(pred, l)
        raise "END"