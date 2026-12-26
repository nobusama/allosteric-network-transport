# The frozen force-field network

`energy_W_frozen.npz` is the force-field network the paper reports, and it is
shipped because it is our own output rather than a third-party deposition, and
because it cannot be rebuilt bit for bit.

| key | contents |
|---|---|
| `W` | 115 x 115, the absolute interaction energy per residue pair |
| `residues` | PSD95 numbering of the 115 rows |
| `forcefield` | `amber14/protein.ff14SB.xml; no cutoff; eps(r)=4r; \|E_el+E_vdW\|` |
| `pdb`, `chain`, `pdb_sha256` | the input structure and its hash |
| `backbone_exclude` | the sequence-separation band that was dropped (2) |
| `w_sha256`, `frozen_on` | the hash of `W`, and when it was frozen |

## Why it is frozen rather than rebuilt

Adding hydrogens with PDBFixer, or with OpenMM's `Modeller`, is not
deterministic: the same structure and the same command give a slightly different
placement each time, and the edge weights follow. Between preparations the
weights agree to a rank correlation of +0.975 to +0.987, which is high, but the
readout they feed is a rank correlation over five residues, where swapping one
adjacent pair, A347 against L353, moves it by 0.103, and the spread over
repeated preparations, +0.67 to +0.87, is two such swaps. Rebuilding the matrix therefore moves a reported
number without anything having changed.

So the matrix is fixed here, and the spread over repeated preparations is
reported in the paper as a range rather than as a point. If you rebuild it from
1BE9 yourself, expect a value inside that range rather than this one.

Reading it back is not a reconstruction of the pipeline: `plmatd/energy.py`
builds a network from a structure, and `analysis/figures_p1.py` prefers this
file when it is present.

## The protonation test

`his_protonation_W.npz` and `his_protonation.json` are the second output kept
here, for the same reason: they are ours, and the preparation is not
deterministic.

The question they answer is whether the arrival order depends on the charge at
the source. His372 is the residue ATD heated, and the obvious objection is that
leaving it neutral is what kept the electrostatic term from mattering. So
hydrogens were added with OpenMM's `Modeller` with the state of 372 specified,
and the whole readout was recomputed for HID, HIE and HIP, changing nothing
else; using one hydrogen-placement route for all three makes protonation the
only variable.

The perturbation is large. Taking the residue to HIP moves the total charge from
-3 to -2 and multiplies the median weight of its own 110 electrostatic edges by
about eight, enough to disturb the rank order of those edges to +0.74.

(Corrected 2026-12-26: the figures above were measured with sequence neighbours
excluded out to one position, while the frozen matrix and every comparison
between rungs exclude two. Under the frozen condition the source has 110
electrostatic edges, not 112, and the rank order is disturbed to +0.74.)

The readout does not move. The correlation with the published arrival order is
+0.87 in all three states, the electrostatic-only network gives +0.21 in all
three, and in each state the observed value sits inside its own shuffled-weight
distribution, at a one-sided p of 0.40 to 0.49.

| key | contents |
|---|---|
| `W_HID`, `W_HIE`, `W_HIP` | the total network in each state |
| `Eel_HID`, `Eel_HIE`, `Eel_HIP` | the electrostatic term alone |
| `residues`, `n_edges`, `backbone_exclude`, `forcefield` | as above |
| `heavy_coords_sha256` | hash of the heavy atoms, which are shared by the three |

`his_protonation.json` carries the readouts themselves: the arrival order and
times, the correlations, the shuffled-weight null for each state, and the
comparison between states. Its `pdb` field was rewritten to a relative path.
