"""接触グラフにも同じ配列隣接の除外をかけた場合の α3 軸（感度確認、2026-12-25）。

**なぜ要るか（外部査読、2026-12-25）**

`diag_alpha3_plmw.py` は接触グラフを `structure_W` のまま使い、その辺数に他を揃えている。
言語モデルのグラフは凍結 config で `|i−j| ≤ 2` を除外しているので、**辺数は一致するが構成が非対称**で、
接触グラフだけが配列隣接に辺を使える。非対称が接触グラフの非検出を作っていないかを確かめる。

**判定（走らせる前に宣言する）**: 除外をかけた接触グラフでも ΔR² が小さいままなら、
非対称は結論を作っていない。大きくなるなら、本文の比較は接触グラフに不利な条件だったことになり、
その旨を明記する。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, pearsonr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from plmatd import eval as ev, graph as g  # noqa: E402
from pdz3_structure_diffusion import residue_atoms, PDB  # noqa: E402
from pilot_paths_three_ways import (  # noqa: E402
    match_density, structure_W, structure_label,
)

XLSX = ROOT / "data/pdz3/hidalgo2026/Suppl_table_energies.xlsx"
ALPHA3 = list(range(394, 403))


def main() -> int:
    d = pd.read_excel(XLSX)
    b = d[d.assay == "Binding"]
    cov = b.groupby("Pos")[["min_disAll_ChelixAll_byResidue", "scHAmin_ligand",
                            "rSASA_1be9"]].first()
    Ys = {k: b[b.energy_term == t].groupby("Pos")["total_mean_kcal_mol"].apply(
              lambda v: np.abs(v).mean())
          for k, t in (("Y_C", "dddg_delC"), ("Y_1st", "ddg_NpdzC"))}

    prot, ca = residue_atoms(PDB, "A", sidechain_only=True)
    lig, _ = residue_atoms(PDB, "B", sidechain_only=False)
    rn = sorted(ca)
    n = len(rn)
    idx = {r: i for i, r in enumerate(rn)}
    lx = np.array([a for v in lig.values() for a in v])
    dl = np.array([np.linalg.norm(np.array(prot[r])[:, None, :] - lx[None, :, :],
                                  axis=-1).min() for r in rn])
    src = [r for r in ALPHA3 if r in idx]
    snk = [r for r in rn if dl[idx[r]] < 5.0 and r not in src]
    si = [idx[r] for r in src]
    ks = [idx[r] for r in snk]
    pos = [p for p in cov.index if p in idx and p not in set(src) | set(snk)]
    ki = np.array([idx[p] for p in pos])
    gap = np.abs(np.subtract.outer(np.array(rn), np.array(rn)))
    iu = np.triu_indices(n, k=1)

    W0 = structure_W(rn)
    n0 = int((W0[iu] > 0).sum())
    W2 = W0.copy()
    W2[gap <= 2] = 0.0
    n2 = int((W2[iu] > 0).sum())
    print(f"{structure_label()} / ソース α3 {len(src)} 残基 / シンク 結合面 {len(snk)} 残基"
          f" / 評価 {len(pos)} 残基")
    print(f"  除外なし {n0} 本（本文の比較の密度基準） / 除外 |i−j|<=2 {n2} 本")

    base = {"B0a α3距離": cov.loc[pos, "min_disAll_ChelixAll_byResidue"].to_numpy(float),
            "B0b リガンド距離": cov.loc[pos, "scHAmin_ligand"].to_numpy(float),
            "B7 rSASA": cov.loc[pos, "rSASA_1be9"].to_numpy(float)}

    for lab, W, ne, renorm in (("接触 除外なし", W0, n0, False),
                               ("接触 除外<=2", W2, n2, False),
                               ("接触 除外<=2 ＋ 注入を再正規化", W2, n2, True)):
        L = g.laplacian(W)
        P = g.pinv_laplacian(L)
        deg = W.sum(1)
        # 孤立した端子を落として注入を残りに再配分する（査読の指摘、2026-12-25）
        si_u = [i for i in si if deg[i] > 0] if renorm else list(si)
        ks_u = [i for i in ks if deg[i] > 0] if renorm else list(ks)
        phi = g.potential(P, si_u, sink=ks_u)
        edges = int((W[iu] > 0).sum())
        iso = int((deg == 0).sum())
        bvec = np.zeros(n)
        bvec[si_u] += 1.0 / len(si_u)
        bvec[ks_u] -= 1.0 / len(ks_u)
        resid = float(np.linalg.norm(L @ phi - bvec))
        print(f"\n  {lab}: 辺 {edges} 本 / 孤立 {iso} 残基 / ソース {len(si_u)} 残基"
              f"（孤立 {sum(deg[i] == 0 for i in si)} 除外前）/ シンク {len(ks_u)} 残基"
              f" / ‖Lφ−b‖ {resid:.2e}")
        for yk, yser in Ys.items():
            y = yser.reindex(pos).to_numpy(float)
            m = np.isfinite(y)
            for v in list(base.values()) + [phi[ki], deg[ki]]:
                m &= np.isfinite(v)
            cc = dict({k: v[m] for k, v in base.items()},
                      **{"B6 次数": deg[ki][m]})
            r = ev.controlled_regression(phi[ki][m], y[m], cc)
            X = np.column_stack([np.ones(int(m.sum()))]
                                + [rankdata(v) for v in cc.values()])
            rs = rankdata(phi[ki][m]) - X @ np.linalg.lstsq(
                X, rankdata(phi[ki][m]), rcond=None)[0]
            ry = rankdata(y[m]) - X @ np.linalg.lstsq(
                X, rankdata(y[m]), rcond=None)[0]
            print(f"    {yk:<6} φ  ΔR² {r.delta_r2:+.4f}  p {r.p_value:.4g}"
                  f"  偏相関 {pearsonr(rs, ry).statistic:+.3f}  n {r.n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
