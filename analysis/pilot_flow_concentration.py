"""流れの集中度を**経路分解に依存しない形**で測る（2026-11-22、外部査読の指摘）。

指摘: 「単一の優勢経路がない」という主張は経路分解に依存している。分解の仕方は一意でない
（§5.39 と Methods で既に明記）ので、**分解を使わない指標も示したい**。

ここで測るのは辺電流の参加比（participation ratio）

    P_edge = (Σ_e |F_e|)² / Σ_e |F_e|²

で、**実効的に何本の辺が流れを担っているか**。すべての流れが 1 本に乗れば 1、
k 本に等しく分かれれば k。分解の手続きを一切使わない。

**ただし経路の本数ではない** ── 経路長とグラフの密度に影響されるので、
(i) 流れが立っている辺の本数 E_pos で割った比、(ii) 同じ密度の位置ナルモデル B8、
の 2 つと並べて初めて読める。判定は計算の前に宣言する:

  宣言 1  P_edge が E_pos のごく一部（< 10%）なら「少数の辺に集中」＝主張が弱まる。
  宣言 2  B8 ナルモデルと比べて P_edge が**小さくなければ**、集中は位置の人工物では説明できない
          ＝「分散した伝導」は本物の W に固有の性質ではなく、この種のグラフ一般の性質である
          （§5.15・§5.30 と同じ向きの、肯定を弱める読み）。

ソース・シンク・閾値の格子・除外は経路分解の図（§5.39）と同一。
実行: python analysis/pilot_flow_concentration.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from plmatd import graph as gg  # noqa: E402
from plmatd import jacobian as jac  # noqa: E402
from pilot_attention_artifact import seq_gap_profile_W  # noqa: E402
from plmatd.structure import contact_W_sidechain, sidechain_atoms  # noqa: E402
from pdz3_structure_diffusion import PDB  # noqa: E402
from pilot_ladder_matched import excl  # noqa: E402
from pilot_paths_three_ways import (  # noqa: E402
    CFG, DEVICE, MODEL, match_density, pdz3_sequence,
)

SOURCE, TARGET, EXCLUDE = 372, 341, 2
CUTS = [float(c) for c in
        os.environ.get("PLMATD_CUTS", "5.5,5.75,6.0,6.5,7.0").split(",")]


def concentration(W: np.ndarray, si: int, ti: int) -> tuple[float, int, float]:
    """(P_edge, 流れの立っている辺の本数, 最大の 1 本の辺が運ぶ割合)."""
    P = gg.pinv_laplacian(gg.laplacian(W))
    F = np.abs(gg.edge_currents(W, gg.potential(P, si, ti)))
    f = F[np.triu_indices_from(F, k=1)]
    f = f[f > 1e-12 * f.max()]
    p = float(f.sum() ** 2 / (f ** 2).sum())
    return p, int(f.size), float(f.max() / f.sum())


def main() -> int:
    print(__doc__)
    seq, rn = pdz3_sequence()
    idx = {r: i for i, r in enumerate(rn)}
    si, ti = idx[SOURCE], idx[TARGET]
    atoms, _ = sidechain_atoms(PDB, "A")

    with np.load(ROOT / "cache/J" / f"{MODEL}_pdz3_1be9A_{DEVICE}.npz",
                 allow_pickle=False) as z:
        assert str(z["sequence"]) == seq
        J = jac.jacobian_to_W(z["J"].astype(np.float32), CFG)

    print(f"{'cut':>6}  {'graph':<14}{'P_edge':>8}{'E_pos':>7}{'P/E':>7}"
          f"{'max edge':>10}")
    for cut in CUTS:
        Wc = excl(contact_W_sidechain({r: atoms[r] for r in rn}, rn, cutoff=cut,
                                      decay=None), rn, EXCLUDE)
        ne = int((np.triu(Wc) > 0).sum())
        Wj = match_density(J, ne)
        graphs = {"contact": Wc, "language model": Wj,
                  "B8 position only": match_density(seq_gap_profile_W(Wj), ne)}
        for name, W in graphs.items():
            p, e, mx = concentration(W, si, ti)
            print(f"{cut:>6.2f}  {name:<14}{p:>8.1f}{e:>7d}{p / e:>7.2f}"
                  f"{mx * 100:>9.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
