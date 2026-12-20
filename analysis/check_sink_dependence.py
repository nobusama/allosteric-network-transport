"""出口を変えても「支配的な 1 本がない」は成り立つか（2026-11-22、外部査読の指摘 1.3）。

指摘:「本文の経路分解は His372 → Ile341 の 1 組だけで、Ile341 は 2005 年の順序の
**途中**の残基。Leu353 や Ala347 を出口にしても同じ結論かは原稿から判断できない。
タイトルが *conduction without a dominant path* である以上、単一の source–sink 対への
依存は弱点になる」。もっともな指摘で、**走らせれば答えが出る**。

**測ること（計算の前に宣言）**
  出口を Ile341 / Ala347 / Leu353 / Phe325 / Ile327 に変え、閾値の格子 5 点 × 2 つの W で
  (1) 最大の 1 本が占める割合、(2) 流れの 50% に要る本数、
  (3) 辺電流の参加比 P_edge（分解に依存しない量）。

**判定（計算の前に宣言）**
  (a) どの出口でも最大の 1 本が過半に届かないなら、本文の主張は出口に依存しない。
  (b) どれか 1 つでも過半を占める出口があるなら、**本文にその出口を明記して主張を限定する**。

実行: python analysis/check_sink_dependence.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from plmatd import graph as g, jacobian as jac  # noqa: E402
from plmatd.structure import contact_W_sidechain, sidechain_atoms  # noqa: E402
from pdz3_structure_diffusion import PDB  # noqa: E402
from pilot_ladder_matched import excl  # noqa: E402
from pilot_paths_three_ways import (  # noqa: E402
    CFG, DEVICE, MODEL, match_density, pdz3_sequence,
)

SOURCE = 372
SINKS = [341, 347, 353, 325, 327]
CUTS = [float(c) for c in
        os.environ.get("PLMATD_CUTS", "5.5,5.75,6.0,6.5,7.0").split(",")]
MIN_FRACTION = 1e-4


def readouts(W: np.ndarray, si: int, ki: int) -> tuple[float, int, float, int]:
    P = g.pinv_laplacian(g.laplacian(W))
    phi = g.potential(P, [si], sink=[ki])
    F = g.edge_currents(W, phi)
    routes = g.decompose_flow(F, phi, [si], [ki], min_fraction=MIN_FRACTION)
    # 2026-12-14: 分母は注入した単位電流に統一する（本文・表 S2 と同じ規約）。
    # 以前は分解で回収できた電流を分母にしており、最後の桁が本文と食い違った。
    tot = 1.0
    sh = sorted((r.flow / tot for r in routes), reverse=True)
    half, acc = 0, 0.0
    for v in sh:
        acc += v; half += 1
        if acc >= 0.5:
            break
    f = np.abs(F)[np.triu_indices_from(F, k=1)]
    f = f[f > 1e-12 * f.max()]
    p_edge = float(f.sum() ** 2 / (f ** 2).sum())
    return (sh[0] if sh else float("nan")), half, p_edge, int(f.size)


def main() -> int:
    print(__doc__)
    seq, rn = pdz3_sequence()
    idx = {r: i for i, r in enumerate(rn)}
    at, _ = sidechain_atoms(PDB, "A")
    with np.load(ROOT / "cache/J" / f"{MODEL}_pdz3_1be9A_{DEVICE}.npz",
                 allow_pickle=False) as z:
        assert str(z["sequence"]) == seq
        Wj_raw = jac.jacobian_to_W(z["J"].astype(np.float32), CFG)

    worst = 0.0
    print(f"\nソース His{SOURCE}、min_fraction = {MIN_FRACTION}、"
          f"配列隣接の除外 |i−j| ≤ {CFG.backbone_exclude}")
    print(f"{'W':<10}{'cut':>6}{'sink':>7}{'最大の1本':>11}{'50%に要る本数':>14}"
          f"{'P_edge':>9}{'電流の立つ辺':>11}")
    for cut in CUTS:
        Wc = excl(contact_W_sidechain({r: at[r] for r in rn}, rn, cutoff=cut,
                                      decay=None), rn, CFG.backbone_exclude)
        ne = int((np.triu(Wc) > 0).sum())
        for lab, W in (("contact", Wc), ("Jacobian", match_density(Wj_raw, ne))):
            for k in SINKS:
                top, half, pe, nz = readouts(W, idx[SOURCE], idx[k])
                worst = max(worst, top)
                print(f"{lab:<10}{cut:>6.2f}{k:>7d}{top:>10.1%}{half:>14d}"
                      f"{pe:>9.1f}{nz:>11d}")
    print(f"\n全 {len(CUTS) * 2 * len(SINKS)} セルでの最大の 1 本の最大値: {worst:.1%}")
    print("判定: " + ("(a) どの出口でも過半に届かない ── 主張は出口に依存しない"
                     if worst < 0.5 else
                     "(b) 過半を占める出口がある ── 本文で主張を限定する"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
