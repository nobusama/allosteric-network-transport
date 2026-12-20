"""段 1 の反復ごとに、到達順序そのものを出す（本文の記述の検算）。"""
import sys; sys.path.insert(0, ".")
import numpy as np
from collections import Counter
from pathlib import Path
sys.path.insert(0, "analysis")
import analysis.figures_p1 as F
from plmatd import energy as en

ctx = F.build()
rn, idx, si, A = ctx["rn"], ctx["idx"], ctx["si"], ctx["A"]
Wc = F.excl(F.contact_W_sidechain(A, rn, cutoff=F.CUT, decay=None), rn, F.EXCLUDE)
ne = int((np.triu(Wc) > 0).sum())
named = [327, 325, 341, 347, 353]
rhos: list[float] = []
for k in range(10):
    topo, pos, _ = en.prepare(Path(F.PDB), chain="A", ph=7.0)
    E_el, E_vd, _ = en.pair_energies(topo, pos, rn, eps_r=en.dielectric_4r)
    Et = np.abs(E_el + E_vd); np.fill_diagonal(Et, 0.0)
    W = F.match_density(F.excl(Et, rn, F.EXCLUDE), ne)
    from pilot_b2_arrival import arrival_times
    rho = F.score(W, si, idx, F.THRESH)[0]
    ta = arrival_times(W, si, F.THRESH)
    t = {r: ta[idx[r]] for r in named}
    order = sorted(named, key=lambda r: t[r])
    print(f"rep {k}: rho={rho:+.2f}  order={order}  "
          + " ".join(f"{r}={t[r]:.3e}" for r in order))
    rhos.append(rho)

# 要約はデータ行から集計する（2026-12-13。手書きの要約が 5/14/1 と誤っていたため）
print("\n要約（上の反復から集計）:")
for v, c in sorted(Counter(f"{r:+.2f}" for r in rhos).items(), reverse=True):
    print(f"  {v}  （{c}/{len(rhos)}）")
