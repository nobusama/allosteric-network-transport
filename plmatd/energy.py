"""A network from force-field non-bonded interaction energies.

Why this exists. Every other network here - structural contacts, attention, the
Jacobian, the masking construction, and their nulls - is a variant of "do these
two residues touch". A conclusion that propagation is set by contact topology
would then hold only among contact-like objects. An energy network is a
different kind of thing:

* it places edges between pairs that are not in contact, since electrostatics
  falls off as 1/r;
* it makes the weights on the pairs that are in contact strongly unequal, since
  a salt bridge and a brush of van der Waals contacts are not the same thing.

It is also the more faithful translation of ATD, which heated the side chain of
one residue and watched kinetic energy spread through the non-bonded terms of a
force field. A binary contact graph is a convenience; this is closer to the
original physics.

And it restores a test that a binary network cannot support: shuffling the
weights of a binary matrix changes nothing, while these weights are continuous,
so "topology or weights" can be asked directly.

The protocol, fixed before the calculation was run:

1. **Structure.** PDBFixer keeps one chain and removes water and heterogens.
   Missing residues are **not** built, so that the set of residues matches the
   other analyses exactly; only missing heavy atoms are added, and hydrogens are
   placed at pH 7.0. His372 is a histidine, so its protonation state could
   matter: the default follows PDBFixer and is recorded.
2. **Force field.** Amber14 (ff14SB, `amber14-all.xml`), no cutoff, no solvent;
   the implicit solvent is represented by the dielectric.
3. **Decomposition.** Per-atom charges, sigma and epsilon come from
   `NonbondedForce`, together with its exceptions (1-2 and 1-3 excluded, 1-4
   scaled), and the sum over atom pairs is taken per residue pair here. The
   exceptions overwrite the combined values directly, so the exclusions and the
   1-4 scaling enter exactly as the force field defines them.
4. **Dielectric**, declared as a sensitivity axis:
   * **eps(r) = 4r** (r in angstroms), the convention for residue interaction
     energy networks - the one reported;
   * eps_r = 1 (vacuum), the extreme that makes long-range electrostatics count
     for as much as possible;
   * eps_r = 78 (uniform), the extreme that screens it as much as possible.
5. **W** = |E_ij|, since a conductance has to be positive. Electrostatics, van
   der Waals and the total are built separately and not mixed; they are
   different physics.
6. **Covalent neighbours (|i - j| <= 1) are set to zero**, because there the
   non-bonded decomposition is inseparable from the bonded terms. A contact
   network with the same exclusion is carried alongside for comparison.
7. **Density** is matched to the edge count of the contact network, as for every
   other network here.

What this does not claim: the energies are evaluated on one static structure, so
nothing here reaches allostery that proceeds through a change of conformation.
No molecular dynamics is run.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

ONE_4PI_EPS0 = 138.935456      # kJ·nm/(mol·e²)
FORCEFIELD = ("amber14-all.xml",)


def dielectric_4r(r_nm: np.ndarray) -> np.ndarray:
    """Distance-dependent dielectric eps(r) = 4r, r in angstroms."""
    return 40.0 * r_nm            # r[A] = 10 r[nm], so 4r = 40 r_nm


def dielectric_const(value: float) -> Callable[[np.ndarray], np.ndarray]:
    """A uniform dielectric."""
    def f(r_nm: np.ndarray) -> np.ndarray:
        return np.full_like(r_nm, float(value))
    return f


HIS_NAMES = ("HIS", "HID", "HIE", "HIP")


def prepare(pdb_path: Path, chain: str = "A", ph: float = 7.0,
            his_variants: dict[int, str] | None = None):
    """Keep one chain, add missing heavy atoms, place hydrogens.

    Missing residues are **not** built: matching the residue set of the other
    analyses comes first.

    `his_variants` maps a histidine residue number to HID, HIE or HIP, fixing
    the protonation of that residue alone; this is the sensitivity check. The
    default, None, leaves it to PDBFixer at the given pH, which is what the
    reported result uses. When variants are given, hydrogen placement switches
    to OpenMM's `Modeller.addHydrogens(variants=...)`.

    Returns (topology, positions, info).
    """
    from openmm.app import PDBFile  # noqa: F401  used internally by pdbfixer
    from pdbfixer import PDBFixer

    fixer = PDBFixer(filename=str(pdb_path))
    # Keep a single chain.
    ids = [c.id for c in fixer.topology.chains()]
    drop = [i for i, cid in enumerate(ids) if cid != chain]
    if drop:
        fixer.removeChains(drop)
    fixer.findMissingResidues()
    fixer.missingResidues = {}          # do not build missing residues
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingAtoms()
    n_heavy = sum(len(v) for v in fixer.missingAtoms.values())
    fixer.addMissingAtoms()

    info = {"heavy_atoms_added": n_heavy, "pH": ph}
    if not his_variants:
        fixer.addMissingHydrogens(ph)
        topology, positions = fixer.topology, fixer.positions
        info["histidines_specified"] = "none (PDBFixer default)"
    else:
        from openmm import app
        want = {int(k): str(v) for k, v in his_variants.items()}
        bad = set(want.values()) - {"HID", "HIE", "HIP"}
        assert not bad, f"unknown histidine variant: {bad}"
        modeller = app.Modeller(fixer.topology, fixer.positions)
        var = []
        for res in modeller.topology.residues():
            v = want.get(int(res.id))
            var.append(v if (v is not None and res.name in HIS_NAMES) else None)
        hit = {int(r.id): v for r, v in zip(modeller.topology.residues(), var)
               if v is not None}
        assert set(hit) == set(want), (
            f"requested residues are not histidines: {set(want) - set(hit)}")
        actual = modeller.addHydrogens(app.ForceField(*FORCEFIELD), pH=ph,
                                       variants=var)
        topology, positions = modeller.topology, modeller.positions
        info["histidines_specified"] = hit
        info["variants_assigned"] = {
            int(r.id): a for r, a in zip(topology.residues(), actual)
            if a in HIS_NAMES}

    info["atoms"] = topology.getNumAtoms()
    info["residues"] = topology.getNumResidues()
    return topology, positions, info


def pair_energies(topology, positions, resnums: list[int],
                  eps_r: Callable[[np.ndarray], np.ndarray] = dielectric_4r,
                  ) -> tuple[np.ndarray, np.ndarray, dict]:
    """Per-residue-pair (electrostatic, van der Waals) energies, in kJ/mol.

    Signed, so a negative entry is attraction. The exceptions - 1-2 and 1-3
    excluded, 1-4 scaled - are taken from OpenMM's `NonbondedForce` and
    overwrite the combined parameters, so they enter exactly as the force field
    defines them.
    """
    import openmm
    from openmm import app, unit

    ff = app.ForceField(*FORCEFIELD)
    system = ff.createSystem(topology, nonbondedMethod=app.NoCutoff,
                             constraints=None, rigidWater=False)
    nb = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))

    na = topology.getNumAtoms()
    q = np.zeros(na)
    sig = np.zeros(na)
    eps = np.zeros(na)
    for i in range(na):
        c, s, e = nb.getParticleParameters(i)
        q[i] = c.value_in_unit(unit.elementary_charge)
        sig[i] = s.value_in_unit(unit.nanometer)
        eps[i] = e.value_in_unit(unit.kilojoule_per_mole)

    # Atom to residue index, for the residues being evaluated.
    want = {r: k for k, r in enumerate(resnums)}
    at_res = np.full(na, -1, dtype=int)
    for res in topology.residues():
        k = want.get(int(res.id))
        if k is None:
            continue
        for a in res.atoms():
            at_res[a.index] = k
    keep = at_res >= 0
    assert keep.sum() > 0, "found no atoms belonging to the requested residues"

    X = np.array([[v.x, v.y, v.z] for v in
                  positions.value_in_unit(unit.nanometer)]) \
        if hasattr(positions, "value_in_unit") else \
        np.array([[v.x, v.y, v.z] for v in positions])

    # Collect the exceptions (exclusions and 1-4).
    exc: dict[tuple[int, int], tuple[float, float, float]] = {}
    for i in range(nb.getNumExceptions()):
        p1, p2, cp, s, e = nb.getExceptionParameters(i)
        exc[(min(p1, p2), max(p1, p2))] = (
            cp.value_in_unit(unit.elementary_charge**2),
            s.value_in_unit(unit.nanometer),
            e.value_in_unit(unit.kilojoule_per_mole),
        )

    n = len(resnums)
    E_el = np.zeros((n, n))
    E_vd = np.zeros((n, n))
    ai = np.where(keep)[0]

    # Lorentz–Berthelot
    D = np.linalg.norm(X[ai][:, None] - X[ai][None], axis=-1)
    np.fill_diagonal(D, np.inf)
    QP = np.outer(q[ai], q[ai])
    SG = 0.5 * (sig[ai][:, None] + sig[ai][None])
    EP = np.sqrt(np.outer(eps[ai], eps[ai]))

    # Overwrite the combined parameters where an exception applies.
    pos_of = {a: k for k, a in enumerate(ai)}
    for (p1, p2), (cp, s, e) in exc.items():
        k1, k2 = pos_of.get(p1), pos_of.get(p2)
        if k1 is None or k2 is None:
            continue
        QP[k1, k2] = QP[k2, k1] = cp
        SG[k1, k2] = SG[k2, k1] = s
        EP[k1, k2] = EP[k2, k1] = e

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        Eel = ONE_4PI_EPS0 * QP / (eps_r(D) * D)
        sr6 = (SG / D) ** 6
        Evd = 4.0 * EP * (sr6**2 - sr6)
    Eel = np.nan_to_num(Eel, nan=0.0, posinf=0.0, neginf=0.0)
    Evd = np.nan_to_num(Evd, nan=0.0, posinf=0.0, neginf=0.0)

    ri = at_res[ai]
    for a in range(n):
        ma = ri == a
        if not ma.any():
            continue
        for b in range(a + 1, n):
            mb = ri == b
            if not mb.any():
                continue
            blk = np.ix_(ma, mb)
            E_el[a, b] = E_el[b, a] = float(Eel[blk].sum())
            E_vd[a, b] = E_vd[b, a] = float(Evd[blk].sum())

    info = {
        "atoms_in_evaluated_residues": int(keep.sum()),
        "exceptions": nb.getNumExceptions(),
        "total_charge": float(q.sum()),
    }
    return E_el, E_vd, info


def energy_W(E: np.ndarray, resnums: list[int], backbone_exclude: int = 1) -> np.ndarray:
    """From a signed energy matrix to a conductance, W = |E|.

    Sequence neighbours within `backbone_exclude` are set to zero; the default
    of 1 is the covalent neighbour, where the non-bonded decomposition cannot be
    separated from the bonded terms.
    """
    W = np.abs(np.asarray(E, dtype=float)).copy()
    np.fill_diagonal(W, 0.0)
    rn = np.asarray(resnums)
    if backbone_exclude > 0:
        gap = np.abs(np.subtract.outer(rn, rn))
        W[gap <= backbone_exclude] = 0.0
    return W
