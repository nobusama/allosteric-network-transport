"""B4a（EVcouplings / plmc）を PDZ3 の判定に組み込む（2026-11-21）。

**位置づけ（§2 の 2026-11-19 決定。B4b と非対称であることが要点）**

* **B4a = 共進化、配列のみ。入力クラスが PLM-W と同じなので H3 の直接の対抗馬**であり、
  B4b（Ohm）のような「上限の参照」ではない。**正面の比較になる。**
* 比較の形は B4b と同一にする ── AUROC の勝ち負けにせず、
  **6 共変量の回帰にもう 1 本の予測子として入れる**（§2）。

走らせ方と残基ごとのスカラーの定義は `plmatd/evcouplings.py` の docstring に計算の前に固定した。
**MSA は Pfam の full alignment（PF00595、焦点 DLG4_RAT/313-391）で、
EVcouplings の既定（jackhmmer × UniRef）からの逸脱は宣言済み。**

**測ること（計算の前に宣言する）**

  T1 **B4a 単独の水準** ── 6 共変量を同時制御したときに共進化が Lehner の結合に残す ΔR²。
  T2 **導管スコアは B4a を足しても残るか** ── 基準 A の回帰に B4a を 7 本目の共変量として加える。
  T3 B4a は何でできているか ── 共変量および各 W の導管スコアとの Spearman。
  T4 名指し ── 5 共変量で残差化した上位 8 に Lehner の主要部位が何個入るか。
  T5 **副次：共進化の結合行列を W の行として基準 A・B に通す**
     （被覆された残基の部分グラフで、他の W も同じ部分グラフに揃えて横並びにする）。

**判定（事前に宣言する。結果を見てから書き換えない）**

* **T1 で B4a が有意に残り、PLM-W が残らない** → **本研究の最も厳しい結論**になる。
  「配列情報だけでも**共進化なら**取れるのに、**PLM の結合では**取れない」。
  §8.5 の PLM 節は「接触地図の品質への還元」ではなく
  「配列情報の使い方として共進化に劣る」と書き直す必要がある。
* **T1 で B4a も残らない** → 定規の校正になる（B4b と同じ形だが、**より強い**）。
  **構造を使わない確立した手法でも通らない**ので、
  本研究の非合格は「既存手法ならできたのに」という比較に使えない。
  ただし **n=46 の検出力の限界**（ΔR² 0.05–0.08 で検出力 80%。これは有意性の必要条件ではなく、
  それ未満の寄与はこの標本数では解像できないという意味）が主因である可能性を
  同時に書く。「共進化に勝った」とは書かない。
* T2 で導管スコアの ΔR² が消える → 我々が測っていたのは共進化と同じものだった。
"""

from __future__ import annotations

import os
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
from plmatd import esmc, eval as ev, jacobian as jac, mask as mask_mod, nulls  # noqa: E402
from plmatd import evcouplings as evc  # noqa: E402
from pdz3_structure_diffusion import residue_atoms, PDB  # noqa: E402
from pilot_attention_artifact import seq_gap_profile_W  # noqa: E402
from pilot_b2_arrival import random_topology  # noqa: E402
from pilot_condition1 import LEHNER_ALLO, XLSX, residualize  # noqa: E402
from pilot_pass_criteria import conduit  # noqa: E402
from pilot_paths_three_ways import (  # noqa: E402
    CFG, DEVICE, MODEL, match_density, pdz3_sequence, structure_W, structure_label,
)

EC_MAIN = Path(os.environ["PLMATD_EC_PDZ3"])
EC_SENS = Path(os.environ.get("PLMATD_EC_PDZ3_SENS", ""))
EC_START = 313          # 焦点 DLG4_RAT/313-391
TOPN = 8
R = 200
SEED = 20261121


def main() -> int:
    print(__doc__)
    print("=" * 100)

    seq, rn = pdz3_sequence()
    idx = {r: i for i, r in enumerate(rn)}
    n = len(rn)

    C, ec_rn, fseq = evc.load_couplings(EC_MAIN, EC_START)
    s_main = evc.per_residue(C, ec_rn)
    ec = {k: dict(zip(ec_rn, v)) for k, v in s_main.items()}
    struct_seq = "".join(dict(zip(rn, seq)).get(r, "?") for r in ec_rn)
    mism = [(r, a, b) for r, a, b in zip(ec_rn, fseq, struct_seq) if a != b]
    print(f"B4a: {EC_MAIN.name} / 焦点列 {len(ec_rn)} 個（残基 {ec_rn[0]}–{ec_rn[-1]}）")
    print(f"  1BE9 の配列との食い違い {len(mism)} 箇所: "
          f"{[f'{r}: Pfam {a} / 1BE9 {b}' for r, a, b in mism] or 'なし'}")
    print(f"  長距離は |i−j| >= {evc.LONG_RANGE}。結合スコアの最大 {C.max():.3f}\n")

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

    # ---- 評価残基：既存の集合 ∩ B4a の被覆 ----
    pos_all = [q for q in cov.index if q in idx and q not in set(face)]
    pos = [q for q in pos_all if q in ec["B4a_top5"]]
    dropped = [q for q in pos_all if q not in ec["B4a_top5"]]
    ki = np.array([idx[q] for q in pos])
    n_allo = sum(1 for q in pos if q in LEHNER_ALLO)
    b4 = {k: np.array([v[q] for q in pos]) for k, v in ec.items()}

    print(f"構造 W の定義: {structure_label()} / 上三角 {n_edges} 本 / config {CFG.hash()}")
    print(f"既存の評価集合 {len(pos_all)} 残基 → B4a の被覆内 {len(pos)} 残基で比較")
    print(f"  落ちた {len(dropped)} 残基: {dropped}（Pfam のドメイン境界の外）")
    print(f"  うち Lehner の主要部位 {n_allo} 個（{[q for q in pos if q in LEHNER_ALLO]}）\n")

    ctrl6 = lambda deg: {
        "B0a": d_src[ki], "B0b": dist_lig[ki], "B1": entropy[ki],
        "B5": ddg_fold.reindex(pos).to_numpy(float), "B6": deg,
        "B7": cov.loc[pos, "rSASA_1be9"].to_numpy(float)}
    comp5 = lambda deg: [d_src[ki], dist_lig[ki], entropy[ki], deg,
                         cov.loc[pos, "rSASA_1be9"].to_numpy(float)]
    deg_s = Ws["構造(参照)"].sum(1)[ki]

    # ---------------- T3 B4a は何でできているか ----------------
    print("=" * 100)
    print(f"### T3 B4a は何と相関しているか（Spearman、評価 {len(pos)} 残基）")
    print("=" * 100)
    base = {"結合面からの距離 B0a": d_src[ki], "リガンド距離 B0b": dist_lig[ki],
            "ESMC エントロピー B1": entropy[ki],
            "ΔΔG_fold B5": ddg_fold.reindex(pos).to_numpy(float),
            "rSASA B7": cov.loc[pos, "rSASA_1be9"].to_numpy(float),
            "構造 W の次数 B6": deg_s}
    print(f"{'':<26}" + "".join(f"{k:>14}" for k in b4))
    for k, v in base.items():
        print(f"    {k:<22}" + "".join(
            f"{spearmanr(b4[j], v).statistic:>+14.3f}" for j in b4))
    print()
    for wname, W in Ws.items():
        print(f"    {wname + ' の導管スコア':<22}" + "".join(
            f"{spearmanr(b4[j], conduit(W, fi)[ki]).statistic:>+14.3f}" for j in b4))
    print()
    print("    B4a の 3 定義どうしの Spearman:")
    ks = list(b4)
    for a in range(len(ks)):
        for b in range(a + 1, len(ks)):
            print(f"      ρ({ks[a]}, {ks[b]}) = "
                  f"{spearmanr(b4[ks[a]], b4[ks[b]]).statistic:+.3f}")
    if EC_SENS.name:
        C2, rn2, _ = evc.load_couplings(EC_SENS, EC_START)
        s2 = evc.per_residue(C2, rn2)
        m2 = {k: dict(zip(rn2, v)) for k, v in s2.items()}
        print(f"\n    配列数の感度（{EC_MAIN.name} 対 {EC_SENS.name}）:")
        for k in b4:
            v2 = np.array([m2[k][q] for q in pos])
            print(f"      ρ({k}) = {spearmanr(b4[k], v2).statistic:+.3f}")
        print(f"      ρ(結合行列そのもの) = "
              f"{spearmanr(C[np.triu_indices(len(rn2), 1)], C2[np.triu_indices(len(rn2), 1)]).statistic:+.3f}")
    print()

    # ---------------- T1 / T2 ----------------
    for yname, yser in Y.items():
        y = yser.reindex(pos).to_numpy(float)
        print("=" * 100)
        print(f"### T1 / T2 ── {yname}")
        print("=" * 100)
        print(f"{'予測子':<14}{'ΔR²（6 共変量を制御）':>24}{'p（入れ子F）':>14}{'生の ρ':>10}")
        print("  " + "-" * 64)
        for k, v in b4.items():
            r = ev.controlled_regression(v, y, ctrl6(deg_s))
            print(f"{k:<14}{r.delta_r2:>+24.3f}{r.p_value:>14.3g}"
                  f"{spearmanr(v, y).statistic:>+10.3f}")
        print()
        print(f"{'W':<14}{'導管 ΔR²（6 共変量）':>22}{'p':>10}"
              f"{'＋B4a を 7 本目に':>20}{'p':>10}{'判定':>16}")
        print("  " + "-" * 94)
        for wname, W in Ws.items():
            c = conduit(W, fi)[ki]
            deg = W.sum(1)[ki]
            r6 = ev.controlled_regression(c, y, ctrl6(deg))
            c7 = dict(ctrl6(deg))
            c7["B4a_top5"] = b4["B4a_top5"]
            r7 = ev.controlled_regression(c, y, c7)
            verdict = ("B4a と別物" if (r6.p_value < 0.05 and r7.p_value < 0.05)
                       else ("B4a に吸収される" if r6.p_value < 0.05 else "そもそも非有意"))
            print(f"{wname:<14}{r6.delta_r2:>+22.3f}{r6.p_value:>10.3g}"
                  f"{r7.delta_r2:>+20.3f}{r7.p_value:>10.3g}{verdict:>16}")
        print()

    # ---------------- T4 名指し ----------------
    print("=" * 100)
    print(f"### T4 名指し ── 5 共変量で残差化した上位 {TOPN} に Lehner の主要部位が何個")
    print("=" * 100)
    print(f"  期待値 {n_allo * TOPN / len(pos):.2f} 個\n")
    print(f"{'予測子':<14}{'上位8':>34}{'的中':>6}{'超幾何 p':>11}")
    print("  " + "-" * 66)
    rows = [(k, v, deg_s) for k, v in b4.items()]
    rows += [(k, conduit(W, fi)[ki], W.sum(1)[ki]) for k, W in Ws.items()]
    for lab, score, deg in rows:
        r = residualize(score, comp5(deg))
        top = np.argsort(-r)[:TOPN]
        h = sum(1 for i in top if pos[i] in LEHNER_ALLO)
        hyp = stats.hypergeom.sf(h - 1, len(pos), n_allo, TOPN) if h else 1.0
        tag = " ".join(f"{'◎' if pos[i] in LEHNER_ALLO else ''}{pos[i]}" for i in top)
        print(f"{lab:<14}{tag:>34}{h:>6}{hyp:>11.3g}")
    print()

    # ---------------- T5 副次：B4a を W の行として ----------------
    print("=" * 100)
    print("### T5（副次）共進化の結合行列を W の行として基準 A に通す")
    print("=" * 100)
    sub_rn = [r for r in ec_rn if r in idx]
    sj = np.array([idx[r] for r in sub_rn])
    sidx = {r: i for i, r in enumerate(sub_rn)}
    cj = np.array([ec_rn.index(r) for r in sub_rn])
    sfi = [sidx[r] for r in face if r in sidx]
    spos = [q for q in pos if q in sidx]
    sk = np.array([sidx[q] for q in spos])
    print(f"  被覆された部分グラフ {len(sub_rn)} 残基（{sub_rn[0]}–{sub_rn[-1]}）、"
          f"ソース（結合面）{len(sfi)} 残基、評価 {len(spos)} 残基")
    print(f"  **他の W も同じ部分グラフに切ってから密度を揃える**（横並びにするため）\n")

    sub = np.ix_(sj, sj)
    Wsub = {k: v[sub] for k, v in Ws.items()}
    Wsub["B4a 共進化"] = C[np.ix_(cj, cj)]
    iu_s = np.triu_indices(len(sub_rn), k=1)
    ne_s = int((Wsub["構造(参照)"][iu_s] > 0).sum())
    Wsub = {k: (v if k == "構造(参照)" else match_density(v, ne_s))
            for k, v in Wsub.items()}
    sdeg = {k: v.sum(1)[sk] for k, v in Wsub.items()}
    sctrl6 = lambda deg: {
        "B0a": d_src[np.array([idx[q] for q in spos])],
        "B0b": dist_lig[np.array([idx[q] for q in spos])],
        "B1": entropy[np.array([idx[q] for q in spos])],
        "B5": ddg_fold.reindex(spos).to_numpy(float), "B6": deg,
        "B7": cov.loc[spos, "rSASA_1be9"].to_numpy(float)}
    rng = np.random.default_rng(SEED)
    for yname, yser in Y.items():
        y = yser.reindex(spos).to_numpy(float)
        print(f"  --- {yname}（評価 {len(spos)} 残基、ナルモデル R = {R}）---")
        print(f"{'W':<14}{'導管 ΔR²':>12}{'入れ子F p':>11}{'A1 p':>9}"
              f"{'A2 ΔR²':>10}{'A2 p':>9}{'合否':>8}")
        print("  " + "-" * 74)
        for wname, W in Wsub.items():
            c = conduit(W, sfi)[sk]
            r6 = ev.controlled_regression(c, y, sctrl6(sdeg[wname]))
            W8 = match_density(seq_gap_profile_W(W), ne_s)
            c8 = conduit(W8, sfi)[sk]
            c7 = dict(sctrl6(sdeg[wname]))
            c7["B8"] = c8
            r7 = ev.controlled_regression(c, y, c7)
            binary = len(np.unique(W[W > 0])) == 1
            null = (lambda: random_topology(W, rng)) if binary else \
                   (lambda: nulls.shuffle_edge_weights(W, rng))
            ds = []
            for _ in range(R):
                V = null()
                ds.append(ev.controlled_regression(
                    conduit(V, sfi)[sk], y, sctrl6(V.sum(1)[sk])).delta_r2)
            ds = np.array(ds)
            p1 = (1 + int((ds >= r6.delta_r2 - 1e-12).sum())) / (1 + len(ds))
            ok = (r6.p_value < 0.05 and p1 < 0.05 and r7.p_value < 0.05)
            print(f"{wname:<14}{r6.delta_r2:>+12.3f}{r6.p_value:>11.3g}{p1:>9.3g}"
                  f"{r7.delta_r2:>+10.3f}{r7.p_value:>9.3g}"
                  f"{'合格' if ok else '不合格':>8}"
                  f"   {'B2c' if binary else 'B2a'} 平均 {ds.mean():+.3f}")
        print()

    print("=" * 100)
    print("【判定の宣言（計算の前に固定、結果を見て書き換えない）】")
    print("  T1 で B4a が残り PLM-W が残らない → 最も厳しい結論。§8.5 の PLM 節を書き直す")
    print("  T1 で B4a も残らない            → 定規の校正（B4b より強い。構造を使わない手法でも通らない）")
    print("  T2 で導管の ΔR² が消える        → 我々が測っていたのは共進化と同じもの")
    print("【§2 の規律】『共進化に勝った』とは書かない。想定した回帰条件で80%の検出力に必要な ΔR² の目安は 0.05–0.08。これより小さい効果も有意になり得る。")
    print("【限界】MSA が Pfam の full（jackhmmer × UniRef ではない）、30,000 本に無作為抽出、")
    print("Pfam のドメイン境界の外（α3 を含む）にはスコアが付かない。すべて計算の前に宣言済み。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
