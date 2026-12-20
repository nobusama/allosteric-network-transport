"""はしごの 4 段を同一条件に揃える（2026-11-21、1 本目の図 2 / 表 2 の再計算）。

**なぜ必要か**

1 本目の骨格は「ATD が要求する材料（構造 ＋ 力場 ＋ 時間発展）を 1 つずつ外しても
ATD 2005 の公表順序との一致が落ちない」というはしごである。ところが段ごとに
**配列隣接の除外条件が違っていた**ので、1 枚の図に並べられる数値になっていない。

    段 1 エネルギー W   `energy_W(..., backbone_exclude=1)`  ── |i−j| ≤ 1 を 0
    段 2 接触 W         `contact_W_sidechain`                ── 除外なし
    段 3 PLM の W       凍結 config の `backbone_exclude=2`  ── |i−j| ≤ 2 を 0

§5.31 が「エネルギー W +0.87 対 構造 W（同じ除外）+0.67」と書き、§5.14 が
「構造 W +0.87」と書いているのはこの差である。**どちらも正しいが同じ表には置けない。**

**この実行ですること**

読み出しは変えない（exp(−tL) の到達順序と ATD 2005 の公表順序の Spearman、閾値 0.003）。
除外を **0 / 1 / 2** に揃えて 4 段を並べ直す。密度はその除外条件での
**構造 W の辺数**に毎回揃え直す（除外で辺が減るので固定値にはできない）。
接触閾値は §5.29 で宣言した感度格子 5 点すべてを回す。

**宣言（計算の前に書く。結果を見て書き換えない）**

* **採用する条件は `backbone_exclude = 2`** ── 理由は凍結した config（§9）の値がそれで、
  **PLM の W はその条件でしか作られていない**こと。4 段を揃える方向は
  「凍結済みの側に残り 3 段を合わせる」以外になく、ここに選択の余地はない。
  成績を見てから 0 や 1 に乗り換えればそれは凍結違反になる。
* PLM の 3 行（Jacobian・W^mask・attention）は**凍結 config のまま = 除外 2 のみ**計算する。
  除外 0/1 で PLM を出すには config を変えることになるので**やらない**。
  除外 0/1 の列は段 1・段 2 の感度の記録である。
* エネルギー W の除外 0 は**物理的に意味がない**ので計算しない（共有結合の隣は結合項と
  不可分で、非結合項だけの和に意味がない。`plmatd/energy.py` のプロトコル 6 に
  計算前から書いてある）。該当セルは「—」と印字する。
* **判定**: 除外 2 で段 1・段 2・段 3 がどれも +0.6 以上なら、はしごは条件を揃えても成立する。
  どれかが +0.3 を下回るなら**図 2 の主張を弱める**。

**追記（2026-11-21、最初の実行の後に足した。理由を書く）**

同じ設定で 2 回走らせたら段 1 の ρ が +0.67 と +0.87 に分かれた。原因は
**pdbfixer の水素付加が走るたびに違う**ことで、§5.31 が「静電だけの W は水素の細部に敏感」と
記録した現象の、合計 W での現れである。n=5 の順位相関では**隣接 1 つの入れ替えで
+0.67 ↔ +0.87 が動く**（A347 と L353 の順）ので、点推定を図に載せてはいけない。
→ **段 1 は前処理を `REPS` 回やり直して範囲で報告する。**
これは判定の緩めではなく**測定の分解能の開示**であり、§5.12 の n=5 の弱点の定量である。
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
from plmatd import energy as en, esmc, jacobian as jac, mask as mask_mod  # noqa: E402
from plmatd.structure import contact_W_sidechain, sidechain_atoms  # noqa: E402
from pdz3_structure_diffusion import PDB  # noqa: E402
from pilot_b2_arrival import score  # noqa: E402
from pilot_paths_three_ways import CFG, DEVICE, MODEL, match_density, pdz3_sequence  # noqa: E402
from pilot_time_evolution import ATD_ORDER, OFF_PATH, SOURCE  # noqa: E402

CUTS = [float(c) for c in
        os.environ.get("PLMATD_CUTS", "5.5,5.75,6.0,6.5,7.0").split(",") if c.strip()]
EXCLUDES = (0, 1, 2)
FROZEN_EXCLUDE = 2
THRESH = 0.003   # 到達が測れる唯一の閾値（0.01/0.03 は到達残基 < 3、§5.12）
REPS = int(os.environ.get("PLMATD_ENERGY_REPS", "5"))   # 段 1 の前処理の反復（水素の置き方）


def excl(W: np.ndarray, rn: list[int], k: int) -> np.ndarray:
    """|i−j| ≤ k を 0 にする。"""
    if k <= 0:
        return np.asarray(W, dtype=float).copy()
    out = np.asarray(W, dtype=float).copy()
    g = np.abs(np.subtract.outer(np.asarray(rn), np.asarray(rn)))
    out[g <= k] = 0.0
    return out


def main() -> int:
    print(__doc__)
    print("=" * 100)
    t0 = time.time()

    seq, rn = pdz3_sequence()
    idx = {r: i for i, r in enumerate(rn)}
    n = len(rn)
    si = idx[SOURCE]

    # ---- 段 3: PLM の W（凍結 config のまま。除外 2 が入っている）----
    backend = esmc.ESMCBackend(MODEL, device=DEVICE)
    plm: dict[str, np.ndarray] = {}
    with np.load(ROOT / "cache/J" / f"{MODEL}_pdz3_1be9A_{DEVICE}.npz",
                 allow_pickle=False) as z:
        assert str(z["sequence"]) == seq
        plm["段 3 Jacobian"] = jac.jacobian_to_W(z["J"].astype(np.float32), CFG)
    plm["段 3 W^mask"] = mask_mod.mask_to_W(backend, seq, CFG, batch_size=20)
    plm["（参考）attention"] = attn_mod.attention_to_W(backend.attention(seq), CFG)

    # ---- 段 1: エネルギー W（力場。水素の置き方が走るたびに違うので REPS 回）----
    print(f"--- 前処理（pdbfixer, Amber14 ff14SB, ε(r)=4r）× {REPS} 回 ---")
    E_reps: list[tuple[np.ndarray, np.ndarray]] = []
    for rep in range(REPS):
        topo, pos, pinfo = en.prepare(Path(PDB), chain="A", ph=7.0)
        E_el, E_vd, einfo = en.pair_energies(topo, pos, rn, eps_r=en.dielectric_4r)
        Et, Ev = np.abs(E_el + E_vd), np.abs(E_vd)
        np.fill_diagonal(Et, 0.0)
        np.fill_diagonal(Ev, 0.0)
        E_reps.append((Et, Ev))
        if rep == 0:
            for k, v in pinfo.items():
                print(f"    {k}: {v}")
            print(f"    {einfo}")
    # 反復どうしの違いの大きさ（辺の重みの順位相関）
    ref = E_reps[0][0][np.triu_indices(n, k=1)]
    rr = [spearmanr(ref, Et[np.triu_indices(n, k=1)]).statistic for Et, _ in E_reps[1:]]
    if rr:
        print(f"    反復間の辺の重みの順位相関（合計 W、rep0 基準）: "
              + " ".join(f"{x:+.4f}" for x in rr))

    # ---- 側鎖重原子（構造 W 用）----
    atoms, _ = sidechain_atoms(PDB, "A")
    A = {r: atoms[r] for r in rn}

    print(f"\nPDZ3 {n} 残基 / ソース {SOURCE} (H372) / 閾値 {THRESH}")
    print(f"config_hash = {CFG.hash()}（PLM は凍結 config のまま = 除外 2）")
    print(f"ATD 2005 の公表順序 {ATD_ORDER} / 経路外の対照 {OFF_PATH}")
    print(f"感度格子 側鎖 {CUTS} Å / 除外 {EXCLUDES}\n")

    rows: dict[tuple[float, int, str], tuple[float, float, int]] = {}

    for cut in CUTS:
        Wc0 = contact_W_sidechain(A, rn, cutoff=cut, decay=None)
        print("=" * 100)
        print(f"### 側鎖 {cut} Å（素の辺 {int((np.triu(Wc0) > 0).sum())} 本）")
        print("=" * 100)
        for k in EXCLUDES:
            Wc = excl(Wc0, rn, k)
            n_edges = int((np.triu(Wc) > 0).sum())
            # 段 1 は反復（水素の置き方）、段 2・3 は決定的なので 1 本
            cand: dict[str, list[np.ndarray] | None] = {
                "段 1 エネルギー W（合計）":
                    None if k == 0 else [excl(Et, rn, k) for Et, _ in E_reps],
                "段 1 （内訳）vdW のみ":
                    None if k == 0 else [excl(Ev, rn, k) for _, Ev in E_reps],
                "段 2 接触 W": [Wc],
            }
            if k == FROZEN_EXCLUDE:
                cand.update({lab: [W] for lab, W in plm.items()})
            print(f"-- 除外 |i−j| ≤ {k}（構造 W の辺 {n_edges} 本に密度を揃える）"
                  + ("　★ 採用する条件" if k == FROZEN_EXCLUDE else ""))
            print(f"   {'段':<26}{'ρ(ATD)':>16}{'Y392 順位':>12}{'到達残基':>10}")
            for lab, Wlist in cand.items():
                if Wlist is None:
                    print(f"   {lab:<26}{'—':>16}{'（定義上なし）':>12}{'—':>10}")
                    continue
                out = [score(match_density(W, n_edges), si, idx, THRESH) for W in Wlist]
                rhos = np.array([o[0] for o in out])
                rows[(cut, k, lab)] = (float(np.nanmin(rhos)), float(np.nanmax(rhos)),
                                       len(out))
                if len(out) == 1:
                    rs = f"{rhos[0]:+.2f}" if np.isfinite(rhos[0]) else "測れない"
                else:
                    rs = (f"{np.nanmin(rhos):+.2f}〜{np.nanmax(rhos):+.2f}"
                          if np.nanmin(rhos) != np.nanmax(rhos)
                          else f"{np.nanmin(rhos):+.2f}（{len(out)} 回一致）")
                offs = [o[1] for o in out]
                os_ = (f"{offs[0]:.0f}" if len(offs) == 1
                       else f"{min(offs):.0f}〜{max(offs):.0f}")
                nf = [o[2] for o in out]
                nfs = (f"{nf[0]}" if len(nf) == 1 else f"{min(nf)}〜{max(nf)}")
                print(f"   {lab:<26}{rs:>16}{os_:>12}{nfs:>10}")
            print()

    # ---- 採用する条件だけを 1 枚の表に ----
    print("=" * 100)
    print(f"### 図 2 / 表 2 に載せる表（除外 |i−j| ≤ {FROZEN_EXCLUDE}、感度格子の全点）")
    print("=" * 100)
    labs = ["段 1 エネルギー W（合計）", "段 1 （内訳）vdW のみ", "段 2 接触 W",
            "段 3 Jacobian", "段 3 W^mask", "（参考）attention"]
    print(f"{'段':<26}" + "".join(f"{f'{c} Å':>16}" for c in CUTS))
    print("  " + "-" * (26 + 16 * len(CUTS)))
    for lab in labs:
        cells = []
        for c in CUTS:
            v = rows.get((c, FROZEN_EXCLUDE, lab))
            if not v or not np.isfinite(v[0]):
                cells.append("—")
            elif v[0] == v[1]:
                cells.append(f"{v[0]:+.2f}")
            else:
                cells.append(f"{v[0]:+.2f}〜{v[1]:+.2f}")
        print(f"{lab:<26}" + "".join(f"{x:>16}" for x in cells))

    print("\n【判定の宣言（計算の前に固定）】")
    print(f"  除外 {FROZEN_EXCLUDE} で段 1・2・3 がどれも +0.6 以上 → はしごは条件を揃えても成立する")
    print("  どれかが +0.3 を下回る → 図 2 の主張を弱める")
    print(f"所要 {time.time() - t0:.0f} 秒")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
