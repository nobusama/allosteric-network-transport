"""5 つの出口すべてで最大ボトルネックの上限を検算し、割合の分母を注入電流に揃える。"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis"))
from plmatd import graph as g, jacobian as jac
from plmatd.structure import sidechain_atoms, contact_W_sidechain
from pilot_ladder_matched import excl
from pilot_paths_three_ways import CFG, SOURCE, match_density, pdz3_sequence

PDB = ROOT / "data/pdb/1be9.pdb"
EXCLUDE, CUTS = 2, [5.5, 5.75, 6.0, 6.5, 7.0]
SINKS = [341, 347, 353, 325, 327]

def bstar(F, phi, si, ti):
    cap = np.where((F > 0) & (phi[:, None] > phi[None, :]), F, 0.0)
    vals = np.unique(cap[cap > 0]); lo, hi, best = 0, len(vals) - 1, 0.0
    while lo <= hi:
        mid = (lo + hi) // 2; adj = cap >= vals[mid]
        seen, st = {si}, [si]
        while st:
            u = st.pop()
            for v in np.nonzero(adj[u])[0]:
                if v not in seen: seen.add(v); st.append(v)
        if ti in seen: best = float(vals[mid]); lo = mid + 1
        else: hi = mid - 1
    return best

seq, rn = pdz3_sequence(); idx = {r: i for i, r in enumerate(rn)}
si = idx[SOURCE]
atoms, _ = sidechain_atoms(PDB, "A"); A = {r: atoms[r] for r in rn}
with np.load(ROOT / "cache/J/esmc-300m_pdz3_1be9A_mps.npz", allow_pickle=False) as z:
    assert str(z["sequence"]) == seq
    WJ = excl(jac.jacobian_to_W(z["J"].astype(np.float32), CFG), rn, EXCLUDE)

print(f"{'sink':>5} {'graph':<16}{'cut':>6}{'inject':>8}{'1st':>9}{'B*':>9}"
      f"{'=?':>4}{'/inject':>9}{'/extracted':>11}{'captured':>10}{'n50 inj':>8}{'n50 ext':>8}")
summary = {}
for ti_res in SINKS:
    ti = idx[ti_res]
    for cut in CUTS:
        Wc = excl(contact_W_sidechain(A, rn, cutoff=cut, decay=None), rn, EXCLUDE)
        ne = int((np.triu(Wc) > 0).sum())
        for lab, W in (("contact", Wc), ("language model", WJ)):
            Wm = match_density(W, ne)
            P = g.pinv_laplacian(g.laplacian(Wm))
            phi = g.potential(P, si, sink=ti)
            F = g.edge_currents(Wm, phi)
            inj = float(F[si, :].sum())
            ps = g.decompose_flow(F, phi, si, ti, min_fraction=1e-4, max_paths=2000)
            fl = np.array([p.flow for p in ps]); tot = fl.sum()
            b = bstar(F, phi, si, ti)
            n50i = int(np.searchsorted(np.cumsum(fl / inj), 0.5) + 1)
            n50e = int(np.searchsorted(np.cumsum(fl / tot), 0.5) + 1)
            ok = "OK" if abs(fl[0] - b) < 1e-9 else "NO"
            print(f"{ti_res:>5} {lab:<16}{cut:>6}{inj:>8.4f}{fl[0]:>9.4f}{b:>9.4f}"
                  f"{ok:>4}{fl[0]/inj:>9.2%}{fl[0]/tot:>11.2%}{tot/inj:>10.2%}"
                  f"{n50i:>8}{n50e:>8}")
            summary.setdefault((ti_res, lab), []).append((fl[0]/inj, fl[0]/tot, n50i, n50e))
print()
for k, v in summary.items():
    a = np.array(v)
    print(f"{k[0]} {k[1]:<16} /inject {a[:,0].min():.2%}-{a[:,0].max():.2%}  "
          f"/extracted {a[:,1].min():.2%}-{a[:,1].max():.2%}  "
          f"n50 inj {int(a[:,2].min())}-{int(a[:,2].max())}  "
          f"ext {int(a[:,3].min())}-{int(a[:,3].max())}")
