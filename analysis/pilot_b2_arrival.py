"""パイロット ── 到達順序の +0.97 を B2（次数のナルモデル）にかける（2026-11-20）。

**なぜ必要か**

`pilot_time_evolution.py` の結果が、現時点で唯一生き残っている主結果:

    exp(−tL) の到達順序と ATD 2005 の公表順序の Spearman
        Jacobian +0.97 / W^mask +0.97 / 構造 +0.87 / attention −0.97

B8（配列隔たりだけのナルモデル）は Jacobian で **−0.97** を出すので、
「位置を見ているだけ」という反論は排除できた（2026-11-19）。
しかし **B8 は位置を統制するが次数を統制しない**。残っている最も安い反論は

    「H372 の近くに次数の大きい残基が並んでいるだけで、順序は次数で決まる」

で、これを殺すのが B2。決定どおり**次数を保存する版を主に使う**。

**2 種類のナルモデルを分けて使う**

* **B2a 重みのシャッフル**（`shuffle_edge_weights`）── 辺の有無（トポロジー）は保ち、
  重みの配置だけを壊す。乱数なので R 回繰り返して経験分布を作り、片側 p 値を出す。
  **トポロジーが保たれるので、これを超えるには「どの辺が太いか」が効いている必要がある。**
* **B2b 強さ保存の配置モデル**（`strength_preserving_null`、W = s_i s_j / Σs）──
  次数以外を完全に捨てた決定的なナルモデル。完全グラフになるので**密度を揃えてから**使う。
  **これが「次数だけで説明できるか」の直接の答え。**

参考として B8 の行も並べ、位置・次数・トポロジーの 3 つを同じ表で読めるようにする。

**判定**

ρ(ATD) の経験的 p 値（B2a）と B2b の 1 点。どちらも本物より小さければ、
到達順序の一致は位置でも次数でもトポロジーでもなく、**重みの配置そのもの**に由来する。
n=5 の順位相関という弱点（§5.12）は変わらないので、結論は「大筋で一致し、
その一致はナルモデルから到達できない」にとどめる。
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from plmatd import attention as attn_mod  # noqa: E402
from plmatd import esmc, jacobian as jac, mask as mask_mod, nulls  # noqa: E402
from plmatd.structure import contact_W  # noqa: E402
from pdz3_structure_diffusion import residue_atoms, PDB  # noqa: E402
from pilot_attention_artifact import seq_gap_profile_W  # noqa: E402
from pilot_paths_three_ways import CFG, DEVICE, MODEL, match_density, pdz3_sequence, structure_W, structure_label  # noqa: E402
from pilot_time_evolution import (  # noqa: E402
    ATD_ORDER,
    OFF_PATH,
    SOURCE,
    THRESHOLDS,
    arrival_times,
)

R = 200  # B2a の繰り返し数

# Reference residues that must be reached before a correlation is computed
# (made switchable 2026-12-26). The default of five is the convention the paper's
# final tallies use. The stored logs were produced under the earlier rule of three;
# set PLMATD_MIN_REACHED=3 to reproduce them. The difference is reported in Methods:
# the edge-count-only null on the language-model graph moves from 0.055 to 0.047,
# and the other nulls by less than 0.006. A correlation over three residues and one
# over five are different quantities, so they are not mixed by default.
MIN_REACHED = int(os.environ.get("PLMATD_MIN_REACHED", "5"))
SEED = 20261120


def random_topology(W: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """B2c ── 重みの集合と辺の本数は保ち、**どのペアを結ぶか**を完全にランダムにする。

    B2a で「重みを壊しても順序が残る」なら、効いているのはトポロジーである。
    その場合 **トポロジー自体を壊したときに初めて崩れる**はずで、それを確かめる対照。
    """
    n = W.shape[0]
    iu = np.triu_indices(n, k=1)
    w = W[iu]
    vals = w[w > 0]
    out = np.zeros(len(w))
    out[rng.choice(len(w), size=len(vals), replace=False)] = rng.permutation(vals)
    M = np.zeros_like(W)
    M[iu] = out
    return M + M.T


def score(W: np.ndarray, si: int, idx: dict[int, int], thresh: float,
          min_reached: int | None = None) -> tuple[float, float, int]:
    """(ρ(ATD), 経路外 Y392 の到達順位, 到達した残基数)。"""
    ta = arrival_times(W, si, thresh)
    finite = np.isfinite(ta)
    order = np.full(len(ta), np.nan)
    order[finite] = np.argsort(np.argsort(ta[finite])) + 1
    named = list(ATD_ORDER)
    pub = np.array([ATD_ORDER[r] for r in named])
    ours = np.array([order[idx[r]] for r in named])
    ok = np.isfinite(ours)
    if min_reached is None:
        min_reached = MIN_REACHED
    rho = (spearmanr(pub[ok], ours[ok]).statistic
           if ok.sum() >= min_reached else np.nan)
    return float(rho), float(order[idx[OFF_PATH]]), int(finite.sum())


def main() -> int:
    print(__doc__)
    print("=" * 88)

    seq, rn = pdz3_sequence()
    idx = {r: i for i, r in enumerate(rn)}
    n = len(rn)
    si = idx[SOURCE]

    backend = esmc.ESMCBackend(MODEL, device=DEVICE)
    Ws: dict[str, np.ndarray] = {}
    with np.load(
        ROOT / "cache/J" / f"{MODEL}_pdz3_1be9A_{DEVICE}.npz", allow_pickle=False
    ) as z:
        assert str(z["sequence"]) == seq
        Ws["Jacobian"] = jac.jacobian_to_W(z["J"].astype(np.float32), CFG)
    Ws["attention"] = attn_mod.attention_to_W(backend.attention(seq), CFG)
    Ws["W^mask"] = mask_mod.mask_to_W(backend, seq, CFG, batch_size=20)
    prot, ca = residue_atoms(PDB, "A", sidechain_only=True)
    X = np.array([ca[r] for r in rn])
    # 構造の参照にも PLM と同じ配列隣接の除外を掛ける（2026-11-22 の訂正）。
    # 掛けないと、密度を揃える基準が「隣接を含む接触数」になり、PLM 側（除外済み）と
    # 条件が揃わない。本文の Methods もこの比較では全行列に除外を掛けると書いている。
    from pilot_ladder_matched import excl as _excl
    Ws["構造(参照)"] = _excl(structure_W(rn), rn, CFG.backbone_exclude)

    iu = np.triu_indices(n, k=1)
    n_edges = int((Ws["構造(参照)"][iu] > 0).sum())
    for k in list(Ws):
        Ws[k] = match_density(Ws[k], n_edges)
    print(f"PDZ3 {n} 残基 / ソース {SOURCE} (H372) / 密度を揃えた（上三角 {n_edges} 本）")
    print(f"config_hash = {CFG.hash()} / B2a は R = {R} 回 / seed = {SEED}")
    print(f"ATD 2005 の公表順序: {ATD_ORDER}（★ の 5 残基）、経路外の対照 {OFF_PATH}\n")

    rng = np.random.default_rng(SEED)
    t0 = time.time()

    for thresh in THRESHOLDS:
        print("=" * 88)
        print(f"### 閾値 {thresh}（ソースの初期値を 1 とした温度）")
        print("=" * 88)
        print(f"{'W':<14}{'ナルモデル':<22}{'ρ(ATD)':>18}{'Y392 順位':>12}{'片側 p':>10}")
        print("  " + "-" * 74)
        for wname, W in Ws.items():
            rho0, off0, _ = score(W, si, idx, thresh)
            print(f"{wname:<14}{'（本物）':<22}{rho0:>+18.2f}{off0:>12.0f}{'—':>10}")

            # --- B2a 重みのシャッフル（トポロジー保存、R 回） ---
            # --- B2c トポロジーのランダム化（辺の本数だけ保存、R 回） ---
            for lab, maker in (
                ("B2a 重みシャッフル", lambda: nulls.shuffle_edge_weights(W, rng)),
                ("B2c トポロジー破壊", lambda: random_topology(W, rng)),
            ):
                rs, offs = [], []
                for _ in range(R):
                    r, o, _ = score(maker(), si, idx, thresh)
                    if np.isfinite(r):
                        rs.append(r)
                    if np.isfinite(o):
                        offs.append(o)
                rs = np.array(rs)
                if rs.size == 0 or not np.isfinite(rho0):
                    print(f"{'':<14}{lab:<22}{'測れない':>18}{'—':>12}{'—':>10}")
                    continue
                # 片側 p：ナルモデルが本物以上の ρ を出す割合（+1 補正）
                p = (1 + int((rs >= rho0 - 1e-12).sum())) / (1 + len(rs))
                omean = f"{np.mean(offs):.0f}" if offs else "—"
                print(f"{'':<14}{lab:<22}"
                      f"{f'{rs.mean():+.2f} ± {rs.std():.2f}':>18}"
                      f"{omean:>12}{p:>10.3g}"
                      f"   最大 {rs.max():+.2f} / {len(rs)} 回")

            # --- B2b 強さ保存の配置モデル（決定的） ---
            # --- B8 参考（位置のみ、決定的） ---
            for lab, Wn in (
                ("B2b 強さ保存（次数のみ）",
                 match_density(nulls.strength_preserving_null(W), n_edges)),
                ("B8 配列隔たりのみ（参考）",
                 match_density(seq_gap_profile_W(W), n_edges)),
            ):
                r, o, _ = score(Wn, si, idx, thresh)
                rc = f"{r:+.2f}" if np.isfinite(r) else "測れない"
                oc = f"{o:.0f}" if np.isfinite(o) else "—"
                print(f"{'':<14}{lab:<22}{rc:>18}{oc:>12}{'—':>10}")
            print()

    print("=" * 88)
    print(f"所要 {time.time() - t0:.0f} 秒")
    print("【注意】2026-11-20 のパイロット。設定 1 つ、振っていない。")
    print("n=5 の順位相関なので、言えるのは「大筋で一致し、その一致はナルモデルから到達できない」まで。")
    print("B2a = トポロジー保存・重み破壊、B2b = 次数のみ、B8 = 位置のみ。3 つで別の反論を殺す。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
