# Pseudogene vs. parent: model comparison

Compares sequence-only classifiers that tell a pseudogene-derived protein (UniProt PE5)
from its functional parent. The comparison covers composition baselines, a Transformer
trained from scratch on amino-acid tokens, and models on ProtT5 embeddings. Every model
uses the same grouped 5-fold split, so no pseudogene is ever tested against a parent or
family member it was trained on.

## Data

- `dataset/clusters_Hong.json`: 658 pseudogene–parent pairs (1316 items). Item `id` 2k−1
  is a pseudogene query, `id` 2k its top BLAST hit with PE1/2. Sequences are full-length
  UniProt sequences.
- `dataset/split.tsv` (built by `data.py`): `id, label, family, group, fold`.
  - `family` is an MMseqs2 cluster of the full sequences (`easy-cluster --min-seq-id 0.5
    -c 0.8 --cov-mode 0`).
  - `group` is a connected component over shared pair, original cluster, family or
    identical sequence. Folds come from `StratifiedGroupKFold` (seed 0). For test fold
    k, fold k+1 is the validation fold used for early stopping.
- `dataset/identity.tsv` (built by `identity.py`): BLAST percent identity of each
  pseudogene to its parent, from `../MMseqs2Preprocessing/blast_results`. Both items of
  a pair get the value. It is used only for reporting.
- `dataset/synthetic.tsv` (built by `augment.py`): optional extra training pairs from
  `MMseqs2Preprocessing/PairPreProcess.py`, a functional protein's BLAST-aligned region
  (label 0) and a copy with 20% random substitutions (label 1). Pairs with an item at
  ≥50% identity over ≥80% of its length to any real item are dropped (570 of 2632
  kept), so they train on every fold and are never validated or tested on.
- `dataset/gencode_2way.tsv` (built by `gencode.py`): balanced GENCODE v50 2-way
  human pairs from branch `origin/gencode` (1049 unique parent proteins, 1 longest
  truncated pseudogene each, 2098 items). `dataset/gencode.tsv` keeps the 989 pairs
  without a UniProt homolog for `--augment gencode`. `dataset/split_merged.tsv` and
  `dataset/identity_merged.tsv` hold the unified 3414-item MMseqs2-grouped 5-fold split
  (1442 groups, 45 spanning both UniProt and GENCODE, 0 crossing folds) for
  `--dataset merged`.
  - `gencode_main_processed` (7332 positive-only human rows) is excluded because no
    paired human negatives exist in the repo (mixing with 68.5% non-human UniProt
    items creates class imbalance and a species shortcut).
  - `origin/philipp:MMseqs2Preprocessing/realgenes.json` is excluded because its
    sequences are BLAST-aligned partial fragments with gap dashes.
- Only the sequence is ever a model input. `data.load_items` drops every annotation
  field.

## Layout

| file | purpose |
| --- | --- |
| `data.py` | items, MMseqs2 re-clustering, groups, folds (core) |
| `run.py` | trains and evaluates one configuration on all folds and seeds (core) |
| `features.py` | sequence features (length, composition, …) and tokens |
| `embed.py` | ProtT5 per-residue (fp16) and mean embeddings → `dataset/embeddings/` |
| `identity.py` | pseudogene–parent identity from the BLAST XML |
| `augment.py` | synthetic training pairs and their embeddings (`run.py --augment`) |
| `gencode.py` | balanced GENCODE 2-way pairs, UniProt filter, merged split and embeddings |
| `models/` | `logreg`, `mlp`, `transformer`, `la` (Light Attention) |
| `run_all.sh` | every compared configuration |
| `report.py` | comparison table with group-bootstrap CIs → `results/summary.md` |

`--branch` selects the input and `--model` selects the architecture:

| branch | vector input (`logreg`, `mlp`) | per-residue input (`transformer`, `la`) |
| --- | --- | --- |
| `length` | log length | one constant token, d=128 |
| `comp` | amino-acid composition (20 fractions of the length) | 256 quantiles of the sorted residues, d=128 |
| `comp-len` | log length and composition | sorted residues, d=128 |
| `meta` | sequence features | learned amino-acid embeddings, d=128 |
| `plm` | mean ProtT5 | ProtT5 per residue projected to d=256 |

`--fuse` adds the meta features before the head. Sequence models use crops of up to
1024 residues: random crops in training, the N-terminal crop in evaluation.

## Commands

Use the `pp2-pseudo` environment, with `mmseqs` on `PATH`. Run from this folder.

```bash
python data.py        # MMseqs2 + groups + folds; prints fold balance and leakage check
python identity.py    # identity file (needs ../MMseqs2Preprocessing/blast_results)
python embed.py       # ProtT5 embeddings, about 1 min on one GPU, about 1 GB on disk
python augment.py PairPreProcess_out.json  # optional synthetic pairs, about 30 s
python gencode.py     # GENCODE 2-way pairs, embeddings and merged split, about 1 min
```

Smoke test (1 fold, 1 seed, 3 epochs, every model):

```bash
./run_all.sh --folds 1 --seeds 1 --epochs 3 --out results/smoke
```

Full comparison (5 folds × 3 seeds) and report:

```bash
./run_all.sh 2>&1 | tee results/run.log
python report.py
```

The same with the synthetic pairs added to training, paired with the runs above:

```bash
./run_all.sh --augment --out results-aug 2>&1 | tee results-aug/run.log
python report.py --results results-aug --baseline results
```

The same with non-homologous GENCODE 2-way pairs added to training (`results-gencode`),
and the unified 3414-item grouped 5-fold benchmark (`results-merged`):

```bash
./run_all.sh --augment gencode --out results-gencode 2>&1 | tee results-gencode/run.log
python report.py --results results-gencode --baseline results
./run_all.sh --dataset merged --out results-merged 2>&1 | tee results-merged/run.log
python report.py --dataset merged --results results-merged
```

Each configuration writes `results/<name>.metrics.tsv` (per-fold accuracy, AUROC, MCC)
and `results/<name>.predictions.tsv` (per-item probabilities). Only
`results/summary.md` is committed.

## Limitations

- The training settings shared by all models (learning rate 3e-4, early stopping on
  validation AUROC) were chosen from validation curves on fold 1. Fold 1 is the
  validation fold for test fold 0, but it is also a test fold in the cross-validation,
  so the reported numbers are not fully independent of that choice. There is no
  per-model tuning.
- Accuracy and MCC use a fixed 0.5 threshold. Early stopping selects for ranking
  (AUROC), not calibration, so these two metrics can understate a model.
