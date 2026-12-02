"""ProtT5 per-residue embeddings (fp16, concatenated in item order) and their means."""

import re

import numpy as np

import data

CHECKPOINT = "Rostlab/prot_t5_xl_half_uniref50-enc"
CHUNK = 1024
DIM = 1024
EMBEDDINGS = data.DATASET / "embeddings"


def load(items):
    """Mean vectors (items, DIM) and per-residue vectors concatenated in item order."""
    ids = np.load(EMBEDDINGS / "ids.npy")
    mean = np.load(EMBEDDINGS / "mean.npy")
    residues = np.load(EMBEDDINGS / "residues.npy", mmap_mode="r")
    assert ids.tolist() == [item["id"] for item in items]
    assert len(residues) == sum(len(item["sequence"]) for item in items)
    return mean, residues


def main():
    import torch
    from transformers import T5EncoderModel, T5Tokenizer

    items = data.load_items()
    tokenizer = T5Tokenizer.from_pretrained(CHECKPOINT, do_lower_case=False)
    encoder = T5EncoderModel.from_pretrained(CHECKPOINT, dtype=torch.float16)
    encoder = encoder.cuda().eval()
    EMBEDDINGS.mkdir(parents=True, exist_ok=True)
    shape = (sum(len(item["sequence"]) for item in items), DIM)
    residues = np.lib.format.open_memmap(
        EMBEDDINGS / "residues.npy", "w+", np.float16, shape
    )
    mean = np.empty((len(items), DIM), np.float32)
    offset = 0
    with torch.inference_mode():
        for k, item in enumerate(items):
            sequence = re.sub(r"[UZOBJ]", "X", item["sequence"])
            for start in range(0, len(sequence), CHUNK):
                chunk = sequence[start : start + CHUNK]
                batch = tokenizer(" ".join(chunk), return_tensors="pt").to("cuda")
                hidden = encoder(**batch).last_hidden_state[0, : len(chunk)]
                residues[offset + start : offset + start + len(chunk)] = hidden.cpu()
            mean[k] = residues[offset : offset + len(sequence)].mean(0, np.float32)
            offset += len(sequence)
    residues.flush()
    np.save(EMBEDDINGS / "mean.npy", mean)
    np.save(EMBEDDINGS / "ids.npy", np.array([item["id"] for item in items]))


if __name__ == "__main__":
    main()
