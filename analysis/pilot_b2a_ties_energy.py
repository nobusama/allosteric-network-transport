"""力場エネルギー W でも B2a の分布を数える。"""
import sys, collections
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/"analysis"))
from plmatd import energy as en, nulls
from pilot_ladder_matched import excl
from pilot_paths_three_ways import CFG, PDB, match_density, pdz3_sequence, structure_W
from pdz3_structure_diffusion import residue_atoms
from pilot_b2_rewire import readout
from pilot_time_evolution import SOURCE

seq, rn = pdz3_sequence(); idx = {r: i for i, r in enumerate(rn)}; si = idx[SOURCE]
Wc = excl(structure_W(rn), rn, CFG.backbone_exclude)
ne = int((Wc[np.triu_indices(len(rn), 1)] > 0).sum())
topo, pos, _ = en.prepare(Path(PDB), chain="A", ph=7.0)
E_el, E_vd, _ = en.pair_energies(topo, pos, rn, eps_r=en.dielectric_4r)
We = excl(np.abs(E_el + E_vd), rn, CFG.backbone_exclude)
np.fill_diagonal(We, 0.0)
We = match_density(We, ne)

rho0 = readout(We, si, idx)[0]
rng = np.random.default_rng(20261123)
vals = np.array([readout(nulls.shuffle_edge_weights(We, rng), si, idx)[0] for _ in range(200)])
print(f"energy W observed rho = {rho0:+.4f}  mean {vals.mean():+.3f} sd {vals.std():.3f}")
for v, k in sorted(collections.Counter(np.round(vals, 4)).items(), key=lambda x: -x[0]):
    print(f"   rho = {v:+.4f}  {k:3d} draws")
ge = int((vals >= rho0-1e-12).sum()); gt = int((vals > rho0+1e-12).sum()); eq = int(np.isclose(vals, rho0).sum())
print(f">= {ge}  > {gt}  == {eq}")
print(f"p(>=)={(1+ge)/201:.3f}  p(>)={(1+gt)/201:.3f}  p(mid)={(1+gt+eq/2)/201:.3f}")
