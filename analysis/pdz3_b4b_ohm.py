"""B4b（Ohm）を PDZ3 の判定に組み込む（2026-11-20）。

**位置づけ（§2 の 2026-11-19 決定をそのまま適用する。ここで緩めない）**

* **B4b = Ohm（構造の接触、パーコレーション）。構造を使うので「競争相手ではなく上限の参照」に収める。**
  PDZ3 のみ。
* **比較の形は AUROC の勝ち負けにしない。**5 共変量の回帰に**もう 1 本の予測子として入れるだけ**。
  この形なら Ohm の走らせ方の揺れが結論を左右せず、公平性の批判が構造的に立たない。

**データ**：`data/pdz3/ohm/ohm_1be9_PDZonly.txt`（Faure 2022 の寄託に同梱。web server 不要）。
残基 311–394 の 83 行、値は [0, 1] に正規化（最大 1 = 残基 318）。
**Ohm は自分のソース（結合部位）を 0 にする規約**で、0 は 13 残基
(322–328, 331, 339, **372**, 376, 379, 380)。
**ATD のソース H372 が Ohm のソース集合に入っている**ことに注意（別の問いを解いている証拠）。
0 はスコアではないので評価から除く。

**測ること（計算の前に宣言する）**

  T1 **Ohm 単独の水準** ── 6 共変量を同時制御したときに Ohm が Lehner の結合に残す ΔR²。
     これが「上限の参照」の値になる。
  T2 **本題：導管スコアは Ohm を足しても残るか** ── 基準 A の回帰に
     **Ohm を 7 本目の共変量として加える**。
  T3 Ohm は何でできているか ── 共変量および各 W の導管スコアとの Spearman。
  T4 名指し（副次）── 5 共変量で残差化した Ohm の上位 8 に Lehner の主要部位が何個入るか。

**判定（事前に宣言する）**

* T2 で導管スコアの ΔR² が**消える** → 我々が測っていたのは Ohm と同じものだった。
  本文は「独立な予測子ではない」と書き直す必要がある
* T2 で**残る** → 導管スコアは Ohm とは別の量である。Ohm は上限の参照として並べるだけでよい

どちらに転んでも決着する。**この宣言は結果を見てから書き換えない。**
Ohm が高い水準を出しても「負けた」とは書かない（構造を使う上限の参照だから。§2）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from plmatd import attention as attn_mod  # noqa: E402
from plmatd import esmc, eval as ev, graph as g, jacobian as jac, mask as mask_mod  # noqa: E402
from pdz3_structure_diffusion import residue_atoms, PDB  # noqa: E402
from pilot_condition1 import LEHNER_ALLO, XLSX, residualize  # noqa: E402
from pilot_pass_criteria import conduit  # noqa: E402
from pilot_paths_three_ways import (  # noqa: E402
    CFG, DEVICE, MODEL, match_density, pdz3_sequence, structure_W, structure_label,
)

OHM = ROOT / "data/pdz3/ohm/ohm_1be9_PDZonly.txt"
TOPN = 8


def load_ohm(path: Path = OHM) -> tuple[dict[int, float], list[int]]:
    """残基番号 → Ohm スコア。0（Ohm のソース）は別に返す。"""
    score, zeros = {}, []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r, v = line.split()
        r, v = int(r), float(v)
        (zeros.append(r) if v == 0.0 else score.__setitem__(r, v))
    return score, zeros


def main() -> int:
    print(__doc__)
    print("=" * 100)

    seq, rn = pdz3_sequence()
    idx = {r: i for i, r in enumerate(rn)}
    n = len(rn)

    ohm, ohm_src = load_ohm()
    print(f"Ohm: {OHM.relative_to(ROOT)} / スコアのある残基 {len(ohm)} 個 "
          f"({min(ohm)}–{max(ohm)}) / ソース（0）{len(ohm_src)} 個 {ohm_src}")
    print(f"ATD のソース H372 は Ohm のソース集合に{'入っている' if 372 in ohm_src else '入っていない'}\n")

    # ---- 既存の判定と完全に同じ下準備 ----
    d = pd.read_excel(XLSX)
    bind = d[d.assay == "Binding"]
    cov = bind.groupby("Pos")[["scHAmin_ligand", "rSASA_1be9"]].first()
    Y = {"Y_C (dddg_delC)": bind[bind.energy_term == "dddg_delC"],
         "Y_1st (ddg_NpdzC)": bind[bind.energy_term == "ddg_NpdzC"]}
    Y = {k: v.groupby("Pos")["total_mean_kcal_mol"].apply(lambda x: np.abs(x).mean())
         for k, v in Y.items()}
    ddg_fold = (d[(d.assay == "Folding") & (d.energy_term == "ddg_NpdzC")]
                .groupby("Pos")["total_mean_kcal_mol"].apply(lambda x: np.abs(x).mean()))

    prot, ca = residue_atoms(PDB, "A", sidechain_only=True)
    lig, _ = residue_atoms(PDB, "B", sidechain_only=False)
    X = np.array([ca[r] for r in rn])
    lx = np.array([a for v in lig.values() for a in v])
    dist_lig = np.array([np.linalg.norm(np.array(prot[r])[:, None, :] - lx[None, :, :],
                                        axis=-1).min() for r in rn])
    face = [r for r in rn if dist_lig[idx[r]] < 5.0]
    fi = [idx[r] for r in face]
    d_src = np.min(np.linalg.norm(X[:, None] - X[None, fi], axis=-1), axis=1)

    backend = esmc.ESMCBackend(MODEL, device=DEVICE)
    lg = backend.logits([seq], batch_size=1)[0]
    pr = np.exp(lg - lg.max(axis=1, keepdims=True))
    pr /= pr.sum(axis=1, keepdims=True)
    entropy = -(pr * np.log(pr + 1e-12)).sum(axis=1)

    Ws: dict[str, np.ndarray] = {}
    with np.load(ROOT / "cache/J" / f"{MODEL}_pdz3_1be9A_{DEVICE}.npz",
                 allow_pickle=False) as z:
        assert str(z["sequence"]) == seq
        Ws["Jacobian"] = jac.jacobian_to_W(z["J"].astype(np.float32), CFG)
    Ws["W^mask"] = mask_mod.mask_to_W(backend, seq, CFG, batch_size=20)
    Ws["attention"] = attn_mod.attention_to_W(backend.attention(seq), CFG)
    Ws["構造(参照)"] = structure_W(rn)
    iu = np.triu_indices(n, k=1)
    n_edges = int((Ws["構造(参照)"][iu] > 0).sum())
    for k in list(Ws):
        Ws[k] = match_density(Ws[k], n_edges)

    # ---- 評価残基：既存の集合 ∩ Ohm にスコアがある残基 ----
    pos_all = [q for q in cov.index if q in idx and q not in set(face)]
    pos = [q for q in pos_all if q in ohm]
    dropped = [q for q in pos_all if q not in ohm]
    ki = np.array([idx[q] for q in pos])
    n_allo = sum(1 for q in pos if q in LEHNER_ALLO)
    o = np.array([ohm[q] for q in pos])

    print(f"構造 W の定義: {structure_label()} / 上三角 {n_edges} 本 / config {CFG.hash()}")
    print(f"既存の評価集合 {len(pos_all)} 残基 → Ohm にスコアがある {len(pos)} 残基で比較")
    print(f"  落ちた {len(dropped)} 残基: {dropped}")
    print(f"  うち Lehner の主要部位 {n_allo} 個（{[q for q in pos if q in LEHNER_ALLO]}）\n")

    ctrl6 = lambda deg: {
        "B0a": d_src[ki], "B0b": dist_lig[ki], "B1": entropy[ki],
        "B5": ddg_fold.reindex(pos).to_numpy(float), "B6": deg,
        "B7": cov.loc[pos, "rSASA_1be9"].to_numpy(float)}
    comp5 = lambda deg: [d_src[ki], dist_lig[ki], entropy[ki], deg,
                         cov.loc[pos, "rSASA_1be9"].to_numpy(float)]

    # ---------------- T3 Ohm は何でできているか ----------------
    print("=" * 100)
    print("### T3 Ohm は何と相関しているか（Spearman、評価 "
          f"{len(pos)} 残基）")
    print("=" * 100)
    base = {"結合面からの距離 B0a": d_src[ki], "リガンド距離 B0b": dist_lig[ki],
            "ESMC エントロピー B1": entropy[ki],
            "ΔΔG_fold B5": ddg_fold.reindex(pos).to_numpy(float),
            "rSASA B7": cov.loc[pos, "rSASA_1be9"].to_numpy(float),
            "構造 W の次数 B6": Ws["構造(参照)"].sum(1)[ki]}
    for k, v in base.items():
        print(f"    ρ(Ohm, {k:<24}) = {spearmanr(o, v).statistic:+.3f}")
    print()
    for wname, W in Ws.items():
        print(f"    ρ(Ohm, {wname + ' の導管スコア':<24}) = "
              f"{spearmanr(o, conduit(W, fi)[ki]).statistic:+.3f}")
    print()

    # ---------------- T1 / T2 ----------------
    for yname, yser in Y.items():
        y = yser.reindex(pos).to_numpy(float)
        print("=" * 100)
        print(f"### T1 / T2 ── {yname}")
        print("=" * 100)
        deg_s = Ws["構造(参照)"].sum(1)[ki]
        r_ohm = ev.controlled_regression(o, y, ctrl6(deg_s))
        print(f"  T1 Ohm 単独（6 共変量を制御、B6 は構造 W の次数）: "
              f"ΔR² = {r_ohm.delta_r2:+.3f}  p(入れ子F) = {r_ohm.p_value:.3g}")
        print(f"     生の Spearman ρ(Ohm, {yname}) = {spearmanr(o, y).statistic:+.3f}\n")
        print(f"{'W':<14}{'導管 ΔR²（6 共変量）':>22}{'p':>10}"
              f"{'＋Ohm を 7 本目に':>20}{'p':>10}{'判定':>14}")
        print("  " + "-" * 92)
        for wname, W in Ws.items():
            c = conduit(W, fi)[ki]
            deg = W.sum(1)[ki]
            r6 = ev.controlled_regression(c, y, ctrl6(deg))
            c7 = dict(ctrl6(deg))
            c7["B4b Ohm"] = o
            r7 = ev.controlled_regression(c, y, c7)
            verdict = ("Ohm と別物" if (r6.p_value < 0.05 and r7.p_value < 0.05)
                       else ("Ohm に吸収される" if r6.p_value < 0.05 else "そもそも非有意"))
            print(f"{wname:<14}{r6.delta_r2:>+22.3f}{r6.p_value:>10.3g}"
                  f"{r7.delta_r2:>+20.3f}{r7.p_value:>10.3g}{verdict:>14}")
        print()

    # ---------------- T4 名指し（副次） ----------------
    print("=" * 100)
    print(f"### T4 名指し（副次）── 5 共変量で残差化した上位 {TOPN} に Lehner の主要部位が何個")
    print("=" * 100)
    print(f"  期待値 {n_allo * TOPN / len(pos):.2f} 個。**Ohm は構造を使うので上限の参照**（§2）\n")
    print(f"{'予測子':<14}{'上位8':>34}{'的中':>6}{'超幾何 p':>11}")
    print("  " + "-" * 66)
    rows = [("B4b Ohm", o, Ws["構造(参照)"].sum(1)[ki])]
    rows += [(k, conduit(W, fi)[ki], W.sum(1)[ki]) for k, W in Ws.items()]
    for lab, score, deg in rows:
        r = residualize(score, comp5(deg))
        top = np.argsort(-r)[:TOPN]
        h = sum(1 for i in top if pos[i] in LEHNER_ALLO)
        hyp = stats.hypergeom.sf(h - 1, len(pos), n_allo, TOPN) if h else 1.0
        tag = " ".join(f"{'◎' if pos[i] in LEHNER_ALLO else ''}{pos[i]}" for i in top)
        print(f"{lab:<14}{tag:>34}{h:>6}{hyp:>11.3g}")

    print("\n" + "=" * 100)
    print("【判定の宣言（計算の前に固定、結果を見て書き換えない）】")
    print("  T2 で導管の ΔR² が消える → 我々が測っていたのは Ohm と同じもの。本文を書き直す")
    print("  T2 で残る            → 導管スコアは Ohm とは別の量。Ohm は上限の参照として並べる")
    print("【§2 の規律】Ohm は構造を使うので『競争相手ではなく上限の参照』。高くても負けたとは書かない。")
    print("【限界】Ohm のスコアは著者の寄託値をそのまま使っている（自分で走らせ直していない）。")
    print("評価残基が Ohm の被覆（311–394、ソース 13 残基を除く）に制限される。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
