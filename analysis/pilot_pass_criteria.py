"""後半 B の合格ラインを引き直す ── 2 つの基準を並べて測る（2026-11-20）。

**なぜ引き直すか**

従来の合格ラインは「構造 W の基準線 ΔR² = +0.014（2026-11-08）を有意に超えるか」だった。
しかし §5.17 で接触定義を Cα から側鎖重原子に変えたところ、
**構造 W 自身の信号（+0.082, p=0.015）が +0.002〜+0.003 に消えた**。
絶対値の基準線は接触定義に依存しすぎる。

**新しい 2 基準（どちらも定義に依存しない形にする）**

(A) **ナルモデル基準** ── 「自分のナルモデルを有意に超えるか」。
    相対量なので定義が変わっても意味が保たれる。
    B8（位置だけ）は決定的な 1 点しか出ないので検定にならない。
    **B2a（トポロジーを保って重みを全シャッフル）を R 回まわして経験分布を作り、片側 p を出す。**
    B8 は参照線として同じ表に並べる。
    B2a はトポロジーを保つので**厳しい**ナルモデル（B2 で見たとおり、読み出しの多くはトポロジーで決まる）。

(B) **名指し基準** ── 「Lehner の主要アロステリック部位 8 個を上位 N に何個入れるか」。
    使うスコアは**実験値を一切含まない共変量で残差化した導管スコア**（条件 1 の (I) と同じ）なので、
    これは予測であって当てはめではない。超幾何検定 ＋ B2a の経験分布の両方で評価する。

**正直な但し書き**
基準 (B) の形（上位 8 個、主要部位 8 個）は、PDZ3 で 3/8 という結果を**見たあとで**決めている。
したがって **PDZ3 では探索的**であり、事前登録された基準として使えるのは別の系である。
基準 (A) は結果を見る前から決めてある「ナルモデルを超えるか」の形式化なので事前的。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from plmatd import attention as attn_mod  # noqa: E402
from plmatd import esmc, eval as ev, graph as g, jacobian as jac, mask as mask_mod, nulls  # noqa: E402
from pdz3_structure_diffusion import residue_atoms, PDB  # noqa: E402
from pilot_attention_artifact import seq_gap_profile_W  # noqa: E402
from pilot_condition1 import LEHNER_ALLO, XLSX, residualize  # noqa: E402
from pilot_conduit_score import hubness_field  # noqa: E402
from pilot_paths_three_ways import (  # noqa: E402
    CFG, DEVICE, MODEL, match_density, pdz3_sequence, structure_W, structure_label,
)

R = 200
SEED = 20261120
TOPN = 8


def conduit(W: np.ndarray, fi: list[int]) -> np.ndarray:
    P = g.pinv_laplacian(g.laplacian(W))
    hub = hubness_field(W, P)
    I = g.node_currents(g.edge_currents(W, g.potential(P, fi, sink=None)))
    return I / (I.sum() or 1) - hub / (hub.sum() or 1)


def main() -> int:
    print(__doc__)
    print("=" * 92)

    seq, rn = pdz3_sequence()
    idx = {r: i for i, r in enumerate(rn)}
    n = len(rn)

    d = pd.read_excel(XLSX)
    bind = d[d.assay == "Binding"]
    cov = bind.groupby("Pos")[["scHAmin_ligand", "rSASA_1be9"]].first()
    Y = {
        "Y_C (dddg_delC)": bind[bind.energy_term == "dddg_delC"],
        "Y_1st (ddg_NpdzC)": bind[bind.energy_term == "ddg_NpdzC"],
    }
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
    p = np.exp(lg - lg.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    entropy = -(p * np.log(p + 1e-12)).sum(axis=1)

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

    pos = [q for q in cov.index if q in idx and q not in set(face)]
    ki = np.array([idx[q] for q in pos])
    n_allo = sum(1 for q in pos if q in LEHNER_ALLO)
    print(f"構造 W の定義: {structure_label()} / 上三角 {n_edges} 本 / config {CFG.hash()}")
    print(f"ソース = 結合面 {len(face)} 残基、一様シンク（冷浴）")
    print(f"評価 {len(pos)} 残基、うち Lehner の主要部位 {n_allo} 個 / B2a は R = {R} 回\n")

    comp_covs = lambda deg: [d_src[ki], dist_lig[ki], entropy[ki], deg[ki],
                             cov.loc[pos, "rSASA_1be9"].to_numpy(float)]

    rng = np.random.default_rng(SEED)

    # ---------------- 基準 A ----------------
    print("=" * 92)
    print("### 基準 A（ナルモデル基準）── 自分のナルモデルを超えるか")
    print("=" * 92)
    print("導管スコアの ΔR²（6 共変量を同時制御）。B2a = トポロジー保存・重み破壊を R 回。")
    print("片側 p = ナルモデルが本物以上の ΔR² を出した割合（+1 補正）。")
    print("**A2 = B8（位置だけのナルモデル）の導管スコアを 7 本目の共変量に入れた上での ΔR²。**")
    print("B2a はトポロジーを保つので位置の人工物を統制できない（attention が通ってしまう）。")
    print("A2 は『位置だけのナルモデルを超えて説明するか』を直接問う。**合格には A1 と A2 の両方が要る。**\n")
    for yname, yser in Y.items():
        y = yser.reindex(pos).to_numpy(float)
        print(f"--- 結果 {yname} ---")
        print(f"{'W':<14}{'本物 ΔR²':>10}{'p(入れ子F)':>11}"
              f"{'B2a 平均':>10}{'B2a 最大':>10}{'A1 p':>9}{'B8':>9}"
              f"{'A2 ΔR²':>10}{'A2 p':>10}{'判定':>8}")
        print("  " + "-" * 99)
        for wname, W in Ws.items():
            def dr2(V):
                s = conduit(V, fi)[ki]
                controls = {
                    "B0a": d_src[ki], "B0b": dist_lig[ki], "B1": entropy[ki],
                    "B5": ddg_fold.reindex(pos).to_numpy(float),
                    "B6": V.sum(1)[ki], "B7": cov.loc[pos, "rSASA_1be9"].to_numpy(float),
                }
                r = ev.controlled_regression(s, y, controls)
                return r.delta_r2, r.p_value

            real, pf = dr2(W)
            nulls_ = np.array([dr2(nulls.shuffle_edge_weights(W, rng))[0] for _ in range(R)])
            W8 = match_density(seq_gap_profile_W(W), n_edges)
            b8 = dr2(W8)[0]
            pe = (1 + int((nulls_ >= real - 1e-12).sum())) / (1 + R)
            # A2: B8 の導管スコアを共変量に加えた上で、本物が残すΔR²
            c8 = conduit(W8, fi)[ki]
            controls2 = {
                "B0a": d_src[ki], "B0b": dist_lig[ki], "B1": entropy[ki],
                "B5": ddg_fold.reindex(pos).to_numpy(float),
                "B6": W.sum(1)[ki], "B7": cov.loc[pos, "rSASA_1be9"].to_numpy(float),
                "B8 の導管スコア": c8,
            }
            r2 = ev.controlled_regression(conduit(W, fi)[ki], y, controls2)
            ok = "合格" if (pe < 0.05 and pf < 0.05 and r2.p_value < 0.05) else "—"
            print(f"{wname:<14}{real:>+10.3f}{pf:>11.3g}{nulls_.mean():>+10.3f}"
                  f"{nulls_.max():>+10.3f}{pe:>9.3g}{b8:>+9.3f}"
                  f"{r2.delta_r2:>+10.3f}{r2.p_value:>10.3g}{ok:>8}")
        print()

    # ---------------- 基準 B ----------------
    print("=" * 92)
    print("### 基準 B（名指し基準）── Lehner の主要部位を上位 8 に何個入れるか")
    print("=" * 92)
    print("スコア = 計算だけで作れる 5 共変量（ソース距離・リガンド距離・保存度・次数・rSASA）で")
    print("残差化した導管スコア。**実験値を一切使わないので予測である。**")
    print(f"期待値 {n_allo * TOPN / len(pos):.2f} 個。超幾何 ＋ B2a の経験分布の両方で評価。\n")
    print(f"{'W':<14}{'上位8':>34}{'的中':>6}{'超幾何 p':>11}"
          f"{'B2a 平均':>10}{'片側 p':>9}{'B8':>6}{'判定':>8}")
    print("  " + "-" * 98)
    for wname, W in Ws.items():
        def hits(V):
            r = residualize(conduit(V, fi)[ki], comp_covs(V.sum(1)))
            top = np.argsort(-r)[:TOPN]
            return sum(1 for i in top if pos[i] in LEHNER_ALLO), [pos[i] for i in top]

        h, top = hits(W)
        nh = np.array([hits(nulls.shuffle_edge_weights(W, rng))[0] for _ in range(R)])
        b8h = hits(match_density(seq_gap_profile_W(W), n_edges))[0]
        hyp = stats.hypergeom.sf(h - 1, len(pos), n_allo, TOPN) if h else 1.0
        pe = (1 + int((nh >= h).sum())) / (1 + R)
        ok = "合格" if (pe < 0.05 and hyp < 0.05 and h > b8h) else "—"
        tag = " ".join(f"{'◎' if r in LEHNER_ALLO else ''}{r}" for r in top)
        print(f"{wname:<14}{tag:>34}{h:>6}{hyp:>11.3g}"
              f"{nh.mean():>10.2f}{pe:>9.3g}{b8h:>6}{ok:>8}")

    print("\n" + "=" * 92)
    print("【但し書き】基準 B の形（上位 8、主要部位 8 個）は PDZ3 で 3/8 を見たあとに決めた。")
    print("PDZ3 では探索的。事前登録された基準として使えるのは別の系。")
    print("基準 A は『ナルモデルを超えるか』の形式化なので事前的。")
    print("B2a はトポロジーを保つ厳しいナルモデル（B2 で読み出しの多くがトポロジーで決まると判明）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
