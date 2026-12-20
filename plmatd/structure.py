"""A contact network, built from a structure.

This is the network the sequence-derived ones are compared against. It is a
reference rather than a competitor: solving the same transport on a contact
graph is close to a Gaussian network model, and that is not where the paper
claims anything new. It is also the network used to check that the machinery
reproduces the arrival order at all.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

__all__ = [
    "parse_pdb_ca",
    "contact_W",
    "sidechain_centroids",
    "sidechain_atoms",
    "contact_W_sidechain",
]

_BACKBONE = {"N", "CA", "C", "O", "OXT"}


def parse_pdb_ca(path: str | Path, chain: str | None = None) -> tuple[np.ndarray, list[int]]:
    """CA coordinates and residue numbers from a PDB file, without Biopython."""
    coords: list[list[float]] = []
    resnums: list[int] = []
    for line in Path(path).read_text().splitlines():
        if not line.startswith("ATOM"):
            continue
        if line[12:16].strip() != "CA" or line[16] not in (" ", "A"):
            continue
        if chain is not None and line[21] != chain:
            continue
        coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        resnums.append(int(line[22:26]))
    return np.array(coords, dtype=float), resnums


def sidechain_centroids(
    path: str | Path, chain: str | None = None
) -> tuple[np.ndarray, list[int]]:
    """Centroid of the side-chain heavy atoms, CA for glycine.

    Matches the definition of the binding interface used by Faure et al.
    """
    acc: dict[int, list[list[float]]] = {}
    ca: dict[int, list[float]] = {}
    for line in Path(path).read_text().splitlines():
        if not line.startswith("ATOM") or line[16] not in (" ", "A"):
            continue
        if chain is not None and line[21] != chain:
            continue
        name = line[12:16].strip()
        if name.startswith("H") or line[76:78].strip() == "H":
            continue
        rn = int(line[22:26])
        xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        if name == "CA":
            ca[rn] = xyz
        if name not in _BACKBONE:
            acc.setdefault(rn, []).append(xyz)
    resnums = sorted(ca)
    out = [np.mean(acc[r], axis=0) if acc.get(r) else ca[r] for r in resnums]
    return np.array(out, dtype=float), resnums


def contact_W(
    coords: np.ndarray, cutoff: float = 7.8, decay: float | None = None
) -> np.ndarray:
    """A contact network from CA distances.

    With `decay=None` the weights are binary, 1 within `cutoff`. With a decay
    they are exp(-d/decay), as in published weighted network models.
    """
    coords = np.asarray(coords, dtype=float)
    d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    W = np.exp(-d / decay) if decay else (d <= cutoff).astype(float)
    W = np.where(d <= cutoff, W, 0.0)
    np.fill_diagonal(W, 0.0)
    return W


def sidechain_atoms(
    path: str | Path, chain: str | None = None
) -> tuple[dict[int, np.ndarray], list[int]]:
    """Side-chain heavy atoms per residue, CA for glycine; hydrogens dropped.

    Where `sidechain_centroids` collapses a residue to one point, this keeps
    every atom, which is what the shortest inter-residue distance needs.
    """
    acc: dict[int, list[list[float]]] = {}
    ca: dict[int, list[float]] = {}
    for line in Path(path).read_text().splitlines():
        if not line.startswith("ATOM") or line[16] not in (" ", "A"):
            continue
        if chain is not None and line[21] != chain:
            continue
        name = line[12:16].strip()
        if name.startswith("H") or line[76:78].strip() == "H":
            continue
        rn = int(line[22:26])
        xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        if name == "CA":
            ca[rn] = xyz
        if name not in _BACKBONE:
            acc.setdefault(rn, []).append(xyz)
    resnums = sorted(ca)
    out = {r: np.array(acc[r] if acc.get(r) else [ca[r]], dtype=float) for r in resnums}
    return out, resnums


def contact_W_sidechain(
    atoms: dict[int, np.ndarray],
    resnums: list[int],
    cutoff: float = 5.0,
    decay: float | None = None,
) -> np.ndarray:
    """A contact network from the shortest side-chain heavy-atom distance.

    This replaced a CA-distance version, and the reason is comparability rather
    than accuracy. ATD heats the side chain of one residue, and the contacts
    other work on this domain is defined by are heavy-atom contacts, so a CA
    graph measures something else: it systematically misses contacts between
    long side chains. Residues 337 and 400, for instance, are 3.61 A apart by
    side-chain heavy atoms and 9.39 A apart by CA, so no CA graph has an edge
    there. Lengthening the CA threshold is not a fix, since it admits hundreds
    of pairs that touch nothing.

    The 5.0 A default is the threshold the binding interface is already defined
    with, on the same quantity; it was matched to an existing definition rather
    than chosen from how it scored.

    Binary weights are the default because shuffling the weights of a contact
    graph entirely leaves the arrival order in place, so a distance decay was
    not doing any work. Dropping it removes one setting. This is a
    simplification the measurements support rather than a tuned choice.
    """
    n = len(resnums)
    A = [np.asarray(atoms[r], dtype=float) for r in resnums]
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = float(
                np.linalg.norm(A[i][:, None, :] - A[j][None, :, :], axis=-1).min()
            )
    W = np.exp(-D / decay) if decay else (D <= cutoff).astype(float)
    W = np.where(D <= cutoff, W, 0.0)
    np.fill_diagonal(W, 0.0)
    return W
