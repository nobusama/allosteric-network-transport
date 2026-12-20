"""図 2B の検算 ── 3 つのグラフを同じ残基集合で比べる（2026-12-13、外部査読）。

**なぜ**: 図 2B は ρ(到達時間, ソースからの 3D 距離) を
言語モデルのグラフ +0.58 と位置だけのナルモデル +0.42 で比べているが、
**前者は 115 残基のうち 95 にしか前線が届かず、後者は全部に届く**。
相関が別の残基集合の上の値なので、グラフの違いと集合の違いが混ざっている。

**検算（新しい主張は作らない）**: Jacobian が到達した残基集合に固定して
3 つとも測り直す。ソースは伝播先ではないので全グラフで除外する
（φ との相関が既にそうしている）。到達閾値・W・密度は図 2 と同一で変えない。
元の全到達での値と到達数も併せて残す。
"""
from __future__ import annotations
import numpy as np
from scipy.stats import spearmanr

import figures_p1 as F
from pilot_attention_artifact import seq_gap_profile_W
from plmatd import graph as gg
from plmatd.structure import sidechain_atoms as _sa


def main() -> int:
    ctx = F.build()
    rn, n, si = ctx["rn"], ctx["n"], ctx["si"]
    at, _ = _sa(F.PDB, "A")
    X = {r: np.asarray(at[r], dtype=float) for r in rn}
    d3 = np.array([float(np.linalg.norm(X[F.SOURCE][:, None] - X[r][None], axis=-1).min())
                   for r in rn])
    taus = np.logspace(-4, 2, 4000)   # Methods が述べる格子（2026-12-13 に統一）

    def arrivals(W):
        hk = gg.HeatKernel.from_laplacian(gg.laplacian(W))
        T0 = np.zeros(n); T0[si] = 1.0
        T = np.array([hk.evolve(t / hk.lambda2, T0) for t in taus])
        a = np.full(n, np.nan)
        for i in range(n):
            hit = np.where(T[:, i] >= F.THRESH)[0]
            if hit.size:
                a[i] = taus[hit[0]]
        return a

    WJ = ctx["Ws"]["PLM Jacobian"]
    graphs = {"PLM Jacobian": WJ,
              "PLM attention": ctx["Ws"]["PLM attention"],
              "B8 (position only)": F.match_density(seq_gap_profile_W(WJ), ctx["n_edges"])}
    arr = {k: arrivals(W) for k, W in graphs.items()}

    # Jacobian が到達した残基、ソースを除く
    matched = np.isfinite(arr["PLM Jacobian"])
    matched[si] = False
    print(f"\n閾値 {F.THRESH}、全 {n} 残基。共通集合 = Jacobian の到達からソースを除いた "
          f"{int(matched.sum())} 残基\n")
    print(f"{'グラフ':<22}{'全到達 ρ':>12}{'到達数':>8}{'共通集合 ρ':>14}{'差':>9}")
    print("-" * 66)
    for k, a in arr.items():
        ok = np.isfinite(a); ok[si] = False
        r_all = spearmanr(d3[ok], a[ok]).statistic
        r_mat = spearmanr(d3[matched], a[matched]).statistic
        print(f"{k:<22}{r_all:>+12.3f}{int(ok.sum()):>8}{r_mat:>+14.3f}{r_mat - r_all:>+9.3f}")

    out = d3[~matched & (np.arange(n) != si)]
    inn = d3[matched]
    print(f"\n除外された {len(out)} 残基のソースからの側鎖距離: "
          f"中央 {np.median(out):.1f} Å（共通集合は {np.median(inn):.1f} Å）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
