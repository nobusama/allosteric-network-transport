"""図 2A（時間発展）と図 8（定常）を構造の上に描くための場を書き出す（2026-11-22、user の指示）。

user の言葉: 「**3 次元のモデル上で、時間ごとにどのように拡散していったかをみれるようにしたい。
あと、Steady State の経路も図を作りたい**」。

ここは**数値を出すだけ**で、絵は `analysis/pymol/fig_fields.py` が PyMOL で描き、
`analysis/figures_p1.py` が組み立てる。**新しい主張はしない** ── 図 1・2 と同じ W、同じソース、
同じ凍結 config を使い、既に本文にある量（熱核 T(t)、ノード電流 I_m、経路分解）を
構造の上に置き直すだけである。

出力: `figures/fields.json`
  times     : 無次元時間 λ₂t の 4 点（スナップショットの時刻）
  heat      : 各時刻の T_i（残基番号 → 値）
  current   : I_m（H372 → I341 の 2 端子注入。経路分解の図と同じ境界条件）
  routes    : 太い順の経路（残基番号の列）と占有率
実行: python analysis/fields_for_pymol.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from plmatd import graph as gg  # noqa: E402
from plmatd import jacobian as jac  # noqa: E402
from pilot_ladder_matched import excl  # noqa: E402
from plmatd.structure import contact_W_sidechain, sidechain_atoms  # noqa: E402
from pdz3_structure_diffusion import PDB  # noqa: E402
from pilot_paths_three_ways import (  # noqa: E402
    CFG,
    DEVICE,
    MODEL,
    match_density,
    pdz3_sequence,
)

SOURCE = 372          # ATD 2005 が加熱した残基
TARGET = 341          # 2005 年の公表経路の終点（経路分解の出口。§5.39）
EXCLUDE = 2           # 凍結した配列隣接の除外
CUT = 6.0             # 他の図と同じ表示上の閾値（選択ではない。§5.29 の格子の 1 点）
TIMES = (3e-3, 1e-2, 3e-2, 1e-1)   # λ₂t。到達時間の閾値 0.003 を挟む 4 点
OUT = ROOT / "figures/fields.json"


def main() -> None:
    seq, rn = pdz3_sequence()
    idx = {r: i for i, r in enumerate(rn)}
    si, ti = idx[SOURCE], idx[TARGET]

    atoms, _ = sidechain_atoms(PDB, "A")
    Wc = excl(contact_W_sidechain({r: atoms[r] for r in rn}, rn, cutoff=CUT,
                                  decay=None), rn, EXCLUDE)
    n_edges = int((np.triu(Wc) > 0).sum())
    with np.load(ROOT / "cache/J" / f"{MODEL}_pdz3_1be9A_{DEVICE}.npz",
                 allow_pickle=False) as z:
        assert str(z["sequence"]) == seq
        W = match_density(jac.jacobian_to_W(z["J"].astype(np.float32), CFG), n_edges)

    L = gg.laplacian(W)
    hk = gg.HeatKernel.from_laplacian(L)
    lam2 = hk.lambda2
    T0 = np.zeros(len(rn))
    T0[si] = 1.0
    heat = {}
    for lt in TIMES:
        T = hk.evolve(lt / lam2, T0)
        heat[f"{lt:g}"] = {str(r): float(T[idx[r]]) for r in rn}
        print(f"λ₂t = {lt:g}:  到達 {int((T > 0.003).sum())}/{len(rn)} 残基, "
              f"max {T.max():.3f}")

    # 定常 ── 経路分解の図（§5.39）と同じ 2 端子の境界条件
    Lp = gg.pinv_laplacian(L)
    phi = gg.potential(Lp, si, ti)
    F = gg.edge_currents(W, phi)
    I = gg.node_currents(F)
    paths = gg.decompose_flow(F, phi, si, ti, min_fraction=1e-4)
    # 分母は注入電流（2026-12-13、外部査読。pilot_flow_grid.decompose と揃える）
    total = float(F[si, :].sum())
    routes = [{"nodes": [int(rn[i]) for i in p.nodes], "share": p.flow / total}
              for p in paths[:5]]
    for r in routes:
        print(f"  {r['share']*100:5.2f}%  " + " → ".join(str(x) for x in r["nodes"]))
    print(f"  経路 {len(paths)} 本、上位 5 本で {sum(r['share'] for r in routes)*100:.1f}%")

    OUT.write_text(json.dumps({
        "source": SOURCE, "target": TARGET, "times": list(TIMES),
        "lambda2": float(lam2), "n_edges": n_edges,
        "heat": heat,
        "current": {str(r): float(I[idx[r]]) for r in rn},
        "potential": {str(r): float(phi[idx[r]]) for r in rn},
        "routes": routes,
        "n_routes": len(paths),
    }, indent=1))
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
