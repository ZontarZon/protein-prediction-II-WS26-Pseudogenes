"""Sequence-only inputs of the meta branch: global features and amino-acid tokens."""

import numpy as np

AMINO = "ACDEFGHIKLMNPQRSTVWY"
TOKENS = len(AMINO) + 2  # padding, amino acids, unknown
KYTE_DOOLITTLE = np.array([1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8, 1.9,
                           -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3])
CHARGE = np.array([(a in "KR") - (a in "DE") for a in AMINO], float)
AROMATIC = np.array([a in "FWY" for a in AMINO], float)
LOOKUP = np.full(256, len(AMINO) + 1)
LOOKUP[np.frombuffer(AMINO.encode(), np.uint8)] = np.arange(1, len(AMINO) + 1)
MAX_LEN = 1024  # residues a sequence model sees


def features(sequences):
    """Log length, composition, GRAVY, net charge, aromaticity, unknown, start Met."""
    length = np.array([len(s) for s in sequences], float)
    composition = np.array([[s.count(a) for a in AMINO] for s in sequences])
    composition = composition / length[:, None]
    columns = (np.log(length), composition, composition @ KYTE_DOOLITTLE,
               composition @ CHARGE, composition @ AROMATIC, 1 - composition.sum(1),
               [s[0] == "M" for s in sequences])
    return np.column_stack(columns).astype(np.float32)


def tokens(sequences):
    """All sequences concatenated as token ids."""
    return LOOKUP[np.frombuffer("".join(sequences).encode(), np.uint8)]


def sorted_residues(sequence, n):
    """Residues at n evenly spaced quantiles of the sorted sequence."""
    s = sorted(sequence)
    return "".join(s[(2 * i + 1) * len(s) // (2 * n)] for i in range(n))


# Vector input (columns of `features`) and per-residue input of each non-PLM branch.
BRANCHES = {
    "length": (slice(1), lambda s: "A" * len(s)),
    "comp": (slice(1, len(AMINO) + 1), lambda s: sorted_residues(s, 256)),
    "comp-len": (slice(len(AMINO) + 1),
                 lambda s: sorted_residues(s, min(len(s), MAX_LEN))),
    "meta": (slice(None), str),
}
