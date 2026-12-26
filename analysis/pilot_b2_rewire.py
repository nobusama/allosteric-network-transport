"""B2b を次数保存の張り替えに置き換える（2026-11-23、外部査読の設計変更）。

**なぜ必要か**

論文の中心の主張は「到達順序を決めているのは重みの大きさではなく、どの残基が
結ばれているか」である。その根拠は 2 つのナルモデルの対比だった:

* **B2a** 辺を保って重みを壊す → 順序は残る（重みは効いていない）
* **B2b** 強さだけを保つ配置モデル → 測れない（ソースが孤立する）

このうち **B2b は適切な対照になっていない**。W = s_i s_j / Σs の上位だけを
残して密度を揃えるので、強さの小さい残基が切り離され、115 残基のグラフが
多数の成分に砕ける。したがって崩れた理由が「トポロジーを失ったから」なのか
「グラフが分断されて測れなかったから」なのか**区別できない**。
B2c（辺数だけ保ってトポロジーを完全にランダム化）も次数分布を保たない。

**この実行で足すもの**

* **B2d 次数保存の張り替え** ── 二重辺交換で各残基の次数・辺の総数・重みの
  多重集合を厳密に保ち、接続先だけを乱す。配列隣接の除外は本物のグラフと
  同じ admissible 集合に制限する（しないとナルモデルだけが |i−j| ≤ 2 の辺を
  持てて位置の効果と交絡する）。
* **B2e 強さ保存の張り替え** ── B2d のあと、既存の辺の上で重みを比例調整して
  各残基の強さ s_i を元に戻す。問いは「トポロジーの情報は各残基の総結合強度を
  超えるか」。

**測ること（計算の前に宣言する）**

1. ρ(ATD) の経験分布と片側 p 値（R 回）。
2. **連結性の記録** ── 各引きの成分数とソースの成分サイズ、ρ が測れた割合。
   さらに「本物と同じ成分数の引き」に条件づけた分布も別に出す。B2b の失敗が
   分断由来だったという診断を、ここで定量的に閉じるため。
3. **5 残基の順位の再現頻度** ── ρ だけでなく各残基の順位の分布と、到達順序
   そのものの頻度表。n=5 の順位相関は離散的なので、ρ の平均だけでは
   「どう崩れたか」が見えない。
4. B2e では達成した強さの一致（ρ(s', s) と最大相対誤差）も出す。

**判定（計算の前に宣言する）**

* **B2d の ρ が本物より明確に低く、片側 p < 0.05** なら、
  「次数ではなく、どの残基とつながっているか」がより強く言える。
  このとき B2b を本文から下げ、B2d を主たるトポロジーのナルモデルにする。
* **B2d が本物と並ぶ**なら、到達順序は次数分布だけで説明できることになり、
  **本文の主張を弱める**（「トポロジー」ではなく「次数分布」と書き直す）。
* **B2e が B2d と同じ結論**なら、トポロジーの情報は総結合強度を超える。
  B2e だけが本物に並ぶなら、効いているのは強さの分布である。

成績を見てから関門を緩めない（§9）。ナルモデルの**追加**は凍結の違反ではない。
"""

from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from plmatd import attention as attn_mod  # noqa: E402
from plmatd import esmc, jacobian as jac, mask as mask_mod, nulls  # noqa: E402
from pilot_attention_artifact import seq_gap_profile_W  # noqa: E402
from pilot_ladder_matched import excl  # noqa: E402
from pilot_paths_three_ways import (  # noqa: E402
    CFG, DEVICE, MODEL, match_density, pdz3_sequence, structure_W, structure_label,
)
from pilot_b2_arrival import MIN_REACHED, random_topology  # noqa: E402
from pilot_time_evolution import (  # noqa: E402
    ATD_ORDER, OFF_PATH, SOURCE, arrival_times,
)

R = int(__import__("os").environ.get("PLMATD_R", "200"))
SEED = 20261123
THRESH = 0.003  # 0.01 / 0.03 は到達残基が 3 未満になり測れない
NAMED = list(ATD_ORDER)


def components(W: np.ndarray, src: int) -> tuple[int, int]:
    """(成分数, ソースの成分サイズ)。"""
    nc, lab = connected_components(W > 0, directed=False)
    return int(nc), int((lab == lab[src]).sum())


def readout(W: np.ndarray, si: int, idx: dict[int, int]) -> tuple[float, tuple, float]:
    """(ρ(ATD), 5 残基の順位, Y392 の順位)。到達しない残基は nan。"""
    ta = arrival_times(W, si, THRESH)
    finite = np.isfinite(ta)
    order = np.full(len(ta), np.nan)
    order[finite] = np.argsort(np.argsort(ta[finite])) + 1
    pub = np.array([ATD_ORDER[r] for r in NAMED])
    ours = np.array([order[idx[r]] for r in NAMED])
    ok = np.isfinite(ours)
    rho = (spearmanr(pub[ok], ours[ok]).statistic
           if ok.sum() >= MIN_REACHED else np.nan)
    return float(rho), tuple(ours), float(order[idx[OFF_PATH]])


def summarise(label: str, rows: list[tuple], rho0: float, nc0: int, sz0: int) -> None:
    """引きの集合を 1 行にまとめて出す。rows = [(rho, ranks, off, nc, sz), ...]"""
    rhos = np.array([r[0] for r in rows], dtype=float)
    ncs = np.array([r[3] for r in rows], dtype=float)
    szs = np.array([r[4] for r in rows], dtype=float)
    ok = np.isfinite(rhos)
    meas = f"{ok.sum()}/{len(rows)}"
    if ok.sum() == 0:
        print(f"{'':<16}{label:<26}{'測れない':>18}{'—':>10}{meas:>9}"
              f"{ncs.mean():>8.1f}{szs.mean():>9.1f}")
        return
    rr = rhos[ok]
    p = (1 + int((rr >= rho0 - 1e-12).sum())) / (1 + len(rr))
    print(f"{'':<16}{label:<26}{f'{rr.mean():+.2f} ± {rr.std():.2f}':>18}"
          f"{p:>10.3g}{meas:>9}{ncs.mean():>8.1f}{szs.mean():>9.1f}"
          f"   最大 {rr.max():+.2f}")
    # 本物と同じ成分数に条件づけた分布（分断の効果を切り離す）
    sel = ok & (ncs == nc0)
    if sel.sum() >= 10:
        rc = rhos[sel]
        pc = (1 + int((rc >= rho0 - 1e-12).sum())) / (1 + len(rc))
        print(f"{'':<16}{'  └ 成分数が本物と同じ引きだけ':<26}"
              f"{f'{rc.mean():+.2f} ± {rc.std():.2f}':>18}{pc:>10.3g}"
              f"{f'{sel.sum()}/{len(rows)}':>9}{nc0:>8}{szs[sel].mean():>9.1f}")


def rank_table(label: str, rows: list[tuple]) -> None:
    """5 残基の順位の分布と、到達順序そのものの頻度（上位 5 通り）。"""
    print(f"    [{label}] 5 残基の順位（公表順: "
          + " ".join(f"{r}={ATD_ORDER[r]}" for r in NAMED) + "）")
    arr = np.array([r[1] for r in rows], dtype=float)
    for j, res in enumerate(NAMED):
        col = arr[:, j]
        fin = np.isfinite(col)
        s = (f"中央 {np.median(col[fin]):.0f} / 平均 {col[fin].mean():.1f}"
             if fin.any() else "到達せず")
        print(f"      {res}  {s}  （到達 {fin.sum()}/{len(rows)}）")
    seq = Counter(
        tuple(int(x) for x in np.argsort(r[1]))
        if np.all(np.isfinite(r[1])) else None
        for r in rows
    )
    tot = sum(v for k, v in seq.items() if k is not None)
    if tot:
        print(f"      到達順序の頻度（5 残基すべて到達した {tot} 回のうち上位 5 通り）:")
        for k, v in sorted(
            ((k, v) for k, v in seq.items() if k is not None),
            key=lambda kv: -kv[1],
        )[:5]:
            print(f"        {[NAMED[i] for i in k]}  {v} 回")


def main() -> int:
    print(__doc__)
    print("=" * 104)
    t0 = time.time()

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
    Ws["構造(参照)"] = excl(structure_W(rn), rn, CFG.backbone_exclude)

    iu = np.triu_indices(n, k=1)
    n_edges = int((Ws["構造(参照)"][iu] > 0).sum())
    for k in list(Ws):
        Ws[k] = match_density(Ws[k], n_edges)

    # 張り替えで使ってよいペア ── 本物のグラフと同じ admissible 集合
    gap = np.abs(np.subtract.outer(np.asarray(rn), np.asarray(rn)))
    allowed = gap > CFG.backbone_exclude

    print(f"PDZ3 {n} 残基 / 構造 {structure_label()} / ソース {SOURCE} (H372)")
    print(f"密度を揃えた（上三角 {n_edges} 本）/ 除外 |i−j| ≤ {CFG.backbone_exclude}")
    print(f"config_hash = {CFG.hash()} / 閾値 {THRESH} / R = {R} / seed = {SEED}")
    print(f"公表順序 {ATD_ORDER}、経路外の対照 {OFF_PATH}\n")

    rng = np.random.default_rng(SEED)

    for wname, W in Ws.items():
        rho0, ranks0, off0 = readout(W, si, idx)
        nc0, sz0 = components(W, si)
        print("=" * 104)
        print(f"### {wname}")
        print("=" * 104)
        print(f"{'W':<16}{'ナルモデル':<26}{'ρ(ATD)':>18}{'片側p':>10}"
              f"{'測れた':>9}{'成分数':>8}{'src成分':>9}")
        print("  " + "-" * 94)
        print(f"{wname:<16}{'（本物）':<26}{rho0:>+18.2f}{'—':>10}"
              f"{'—':>9}{nc0:>8}{sz0:>9}"
              f"   順位 {[None if not np.isfinite(x) else int(x) for x in ranks0]}")

        draws: dict[str, list[tuple]] = {}
        fracs: dict[str, list[float]] = {}
        extra: dict[str, list[float]] = {}
        s_true = W.sum(axis=1)

        for lab, maker in (
            ("B2a 重みシャッフル", lambda: (nulls.shuffle_edge_weights(W, rng), 1.0)),
            ("B2c トポロジー破壊", lambda: (random_topology(W, rng), 1.0)),
            ("B2d 次数保存の張り替え",
             lambda: nulls.degree_preserving_rewire(W, rng, allowed=allowed)),
            ("B2e 強さ保存の張り替え",
             lambda: nulls.strength_preserving_rewire(W, rng, allowed=allowed)),
        ):
            rows, ff, ee = [], [], []
            for _ in range(R):
                Wn, frac = maker()
                rows.append(readout(Wn, si, idx) + components(Wn, si))
                ff.append(frac)
                if lab.startswith("B2e"):
                    s2 = Wn.sum(axis=1)
                    m = s_true > 0
                    ee.append(float(np.abs(s2[m] / s_true[m] - 1.0).max()))
            draws[lab] = rows
            fracs[lab] = ff
            extra[lab] = ee
            summarise(lab, rows, rho0, nc0, sz0)

        # B2b（従来）と B8（位置のみ）は決定的なので 1 点
        for lab, Wn in (
            ("B2b 強さの積・密度揃え（従来）",
             match_density(nulls.strength_preserving_null(W), n_edges)),
            ("B8 配列隔たりのみ（参考）",
             match_density(seq_gap_profile_W(W), n_edges)),
        ):
            r, rk, o = readout(Wn, si, idx)
            nc, sz = components(Wn, si)
            rc = f"{r:+.2f}" if np.isfinite(r) else "測れない"
            print(f"{'':<16}{lab:<26}{rc:>18}{'—':>10}{'—':>9}{nc:>8}{sz:>9}")

        print()
        print(f"    交換の達成率 B2d {np.mean(fracs['B2d 次数保存の張り替え']):.3f}"
              f" / B2e {np.mean(fracs['B2e 強さ保存の張り替え']):.3f}"
              "（目標交換数に対する実際の交換数）")
        if extra["B2e 強さ保存の張り替え"]:
            e = np.array(extra["B2e 強さ保存の張り替え"])
            print(f"    B2e の強さの復元：最大相対誤差の中央 {np.median(e):.2e}"
                  f" / 最悪 {e.max():.2e}")
        print()
        rank_table("本物", [(rho0, ranks0, off0, nc0, sz0)])
        rank_table("B2d", draws["B2d 次数保存の張り替え"])
        rank_table("B2e", draws["B2e 強さ保存の張り替え"])
        print()

    print("=" * 104)
    print(f"所要 {time.time() - t0:.0f} 秒")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
