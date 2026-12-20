"""Coevolution couplings, read from `plmc`.

Why this comparison is here. Coevolution takes the same input as the network
read from a language model - a sequence and nothing else - so it is the direct
competitor for the question of whether sequence alone is enough, and it sits on
the axis the paper is about: evolution is an outcome, transport is a process. It
is not an upper reference in the way a structure-based method is.

The protocol, fixed before the calculation was run:

1. **The inference engine is the one EVcouplings itself uses.** `plmc`
   (pseudo-likelihood DCA) was built from source and run with the parameters
   EVcouplings sets by default: `-lh 0.01` for the fields, `-le 0.01*(L-1)*(q-1)`
   for the couplings, `-m 100` iterations, `-t 0.2` for sequence reweighting at
   80% identity, `-g` to ignore gaps, and a focus sequence so that only its
   non-gap columns are kept. The score is the APC-corrected Frobenius norm,
   which is what `plmc` reports by default.

2. **The alignment is not built the way EVcouplings builds it, and this is a
   declared deviation.** EVcouplings runs jackhmmer against UniRef; neither
   UniRef nor HMMER was available here, so Pfam full alignments were used
   instead: PF00595 (PDZ domain) with focus `DLG4_RAT/313-391`, and PF00001
   (7tm_1) with focus `ADRB2_HUMAN/50-326`. Two consequences follow. Residues
   outside the domain get no score at all, so the coverage has to be reported
   with every result; and the Pfam domain boundary, rather than anything about
   the protein, decides what can be evaluated.

3. **No columns are dropped.** EVcouplings discards columns below 70% occupancy,
   which would silently remove residues from the evaluation set. Every focus
   column is kept and the occupancy is reported as a diagnostic instead.
   Sequences covering less than half of the focus columns are dropped, as in
   EVcouplings.

4. **The alignments are subsampled, which is the second declared deviation.**
   The Pfam full alignments hold 430,000 and 320,000 sequences, and the
   reweighting step is quadratic in that number. 30,000 sequences were drawn at
   random, with the focus sequence always kept, and a run at 10,000 is reported
   alongside as a sensitivity check. The assumption this rests on is that
   reweighting already corrects for redundancy, so a random subsample preserves
   the composition of the family.

The per-residue scalar, also fixed before the calculation:

* **`B4a_top5`**, the one reported - the sum of the five largest long-range
  (|i - j| >= 5) coupling scores of residue i. Long-range only, to exclude the
  trivial couplings between sequence neighbours; five, to follow the convention
  of reading the strongest couplings and to keep the sum from scaling with
  length.
* `B4a_nL`, a sensitivity - how often residue i appears among the L strongest
  long-range couplings, L being the number of focus columns.
* `B4a_sum`, a sensitivity - the sum of all long-range coupling scores.

The coupling matrix can also be used directly as a continuous network, matched
in density to the contact network like every other one here. That goes beyond
the single column the comparison asked for, and is worth doing because
coevolution is a sequence-only competitor. Residues outside the coverage carry
no edges, so every network has to be restricted to the covered residues before
they can be compared.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

__all__ = ["load_couplings", "per_residue", "LONG_RANGE"]

LONG_RANGE = 5          # |i - j| >= 5 counts as long range


def load_couplings(path: Path, start: int, expect_seq: str | None = None,
                   ) -> tuple[np.ndarray, list[int], str]:
    """Read a `plmc` couplings file.

    Six columns, `RES_I FOCUS_AI RES_J FOCUS_AJ 0 SCORE`, where `RES_I` is the
    1-based index of a focus column and not a residue number. Adding `start`,
    the first number in the focus identifier's `/start-end`, converts it.

    Returns the coupling matrix, the residue numbers, and the focus sequence.
    The matrix is symmetric with a zero diagonal.
    """
    rows = []
    aa: dict[int, str] = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        f = line.split()
        i, ai, j, aj, s = int(f[0]), f[1], int(f[2]), f[3], float(f[5])
        aa[i], aa[j] = ai, aj
        rows.append((i, j, s))
    L = max(aa)
    assert set(aa) == set(range(1, L + 1)), "the focus column indices have gaps"
    seq = "".join(aa[k] for k in range(1, L + 1))
    if expect_seq is not None:
        assert seq == expect_seq, f"focus sequence does not match:\n  plmc     {seq}\n  expected {expect_seq}"
    C = np.zeros((L, L))
    for i, j, s in rows:
        C[i - 1, j - 1] = C[j - 1, i - 1] = s
    np.fill_diagonal(C, 0.0)
    return C, [start + k for k in range(L)], seq


def per_residue(C: np.ndarray, resnums: list[int], top: int = 5,
                ) -> dict[str, np.ndarray]:
    """The three per-residue scalars defined in the module docstring."""
    rn = np.asarray(resnums)
    gap = np.abs(np.subtract.outer(rn, rn))
    M = np.where(gap >= LONG_RANGE, C, -np.inf)
    srt = np.sort(M, axis=1)[:, ::-1]
    top5 = np.where(np.isfinite(srt[:, :top]), srt[:, :top], 0.0).sum(1)

    Cl = np.where(gap >= LONG_RANGE, C, 0.0)
    iu = np.triu_indices(len(rn), k=1)
    order = np.argsort(-Cl[iu])[: len(rn)]        # the L strongest long-range couplings
    cnt = np.zeros(len(rn))
    for k in order:
        if Cl[iu][k] <= 0:
            continue
        cnt[iu[0][k]] += 1
        cnt[iu[1][k]] += 1
    return {"B4a_top5": top5, "B4a_nL": cnt, "B4a_sum": Cl.sum(1)}
