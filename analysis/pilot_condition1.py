"""パイロット ── 条件 1：共変量で説明できない超過分を Lehner と照合する（2026-11-19）。

**経路の定義（2026-11-19 に確定した 2 条件）**

  条件 1: 共変量で説明できない超過分であること  ← 本スクリプト
  条件 2: ソースに依存すること（導管スコア）    ← `pilot_conduit_score.py`

**2 つを分けて測る**

(I) **予測（残基の名指し）**: 導管スコアを**計算だけで作れる共変量**に回帰した残差。
    実験値を一切使わないので、これは**予測**になる。
    共変量: ソース距離・リガンド距離・保存度（ESMC エントロピー）・次数・rSASA
    → 残差の上位残基が「経路上」の予測。ATD 2005 の論理と同じ形で変異実験にかけられる。

(II) **検定（Lehner との照合）**: 入れ子 F 検定。6 共変量（上の 5 つ ＋ B5 ΔΔG_fold）を
    同時制御した上で、導管スコアが Lehner の Binding を説明するか。
    **検出力の注意**: n ≈ 46、共変量 6 本で df ≈ 38。80% 検出力に必要な ΔR² は 0.05–0.08。
    2026-11-08 の構造 W 基準線（ΔR² = 0.014, p = 0.37）は**検出力 20%** の検定だった。
    だから p 値ではなく**効果量と名指しした残基**を主に読む。

**B8 の対照を全行に入れる**（2026-11-19 の決定）
    各 W を `|i−j|` の関数に潰したナルモデル W から同じ導管スコアを作り、同じ回帰にかける。
    ナルモデルが同じ ΔR² を出すなら、本物は位置以上のものを持たない。
    `pilot_conduit_score.py` の上位（337/336/338/340）は**配列上連続**なので必須。

**照合先**: Hidalgo-Carcedo … Lehner, Nat Commun 2026, 17:2934（PDZ3 の ddPCA）。
    折り畳みと結合を分離した ΔΔG。312–377 の 61 残基（319/332/351/356/363 は欠落）。
    README に記録した主要アロステリック部位（結合面外、Binding で濃縮）:
        318, 329, 330, 336, 337, 341, 347, 373
    **注意**: この 8 個との一致は `pilot_conduit_score.py` の結果を見た**後**に気づいた。
    事後の観察なので、濃縮の検定は探索的なものとして扱う。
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
from plmatd import esmc, eval as ev, graph as g, jacobian as jac, mask as mask_mod  # noqa: E402
from plmatd.structure import contact_W  # noqa: E402
from pdz3_structure_diffusion import residue_atoms, PDB  # noqa: E402
from pilot_attention_artifact import seq_gap_profile_W  # noqa: E402
from pilot_conduit_score import hubness_field  # noqa: E402
from pilot_paths_three_ways import CFG, DEVICE, MODEL, match_density, pdz3_sequence, structure_W, structure_label  # noqa: E402

XLSX = ROOT / "data/pdz3/hidalgo2026/Suppl_table_energies.xlsx"
# README に記録済み（2026-10-02 に bysite ファイルから確認）
LEHNER_ALLO = [318, 329, 330, 336, 337, 341, 347, 373]


def residualize(score: np.ndarray, covs: list[np.ndarray]) -> np.ndarray:
    """score を共変量に（順位で）回帰した残差。大きいほど『説明できない超過分』。"""
    s = stats.rankdata(score)
    C = np.column_stack([np.ones(len(s))] + [stats.rankdata(c) for c in covs])
    beta, *_ = np.linalg.lstsq(C, s, rcond=None)
    return s - C @ beta


def main() -> int:
    print(__doc__)
    print("=" * 84)

    seq, rn = pdz3_sequence()
    idx = {r: i for i, r in enumerate(rn)}
    n = len(rn)

    # ---------------- 実験データ ----------------
    d = pd.read_excel(XLSX)
    bind = d[d.assay == "Binding"]
    cov = bind.groupby("Pos")[["scHAmin_ligand", "rSASA_1be9"]].first()
    Y = {
        "Y_C (dddg_delC)": bind[bind.energy_term == "dddg_delC"],
        "Y_1st (ddg_NpdzC)": bind[bind.energy_term == "ddg_NpdzC"],
    }
    Y = {
        k: v.groupby("Pos")["total_mean_kcal_mol"].apply(lambda x: np.abs(x).mean())
        for k, v in Y.items()
    }
    ddg_fold = (
        d[(d.assay == "Folding") & (d.energy_term == "ddg_NpdzC")]
        .groupby("Pos")["total_mean_kcal_mol"]
        .apply(lambda x: np.abs(x).mean())
    )

    # ---------------- 構造とソース ----------------
    prot, ca = residue_atoms(PDB, "A", sidechain_only=True)
    lig, _ = residue_atoms(PDB, "B", sidechain_only=False)
    X = np.array([ca[r] for r in rn])
    lx = np.array([a for v in lig.values() for a in v])
    dist_lig = np.array(
        [np.linalg.norm(np.array(prot[r])[:, None, :] - lx[None, :, :], axis=-1).min()
         for r in rn]
    )
    face = [r for r in rn if dist_lig[idx[r]] < 5.0]
    fi = [idx[r] for r in face]
    d_src = np.min(np.linalg.norm(X[:, None] - X[None, fi], axis=-1), axis=1)

    backend = esmc.ESMCBackend(MODEL, device=DEVICE)
    lg = backend.logits([seq], batch_size=1)[0]
    p = np.exp(lg - lg.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    entropy = -(p * np.log(p + 1e-12)).sum(axis=1)

    Ws: dict[str, np.ndarray] = {}
    with np.load(
        ROOT / "cache/J" / f"{MODEL}_pdz3_1be9A_{DEVICE}.npz", allow_pickle=False
    ) as z:
        assert str(z["sequence"]) == seq
        Ws["Jacobian"] = jac.jacobian_to_W(z["J"].astype(np.float32), CFG)
    Ws["attention"] = attn_mod.attention_to_W(backend.attention(seq), CFG)
    Ws["W^mask"] = mask_mod.mask_to_W(backend, seq, CFG, batch_size=20)
    Ws["構造(参照)"] = structure_W(rn)
    iu = np.triu_indices(n, k=1)
    n_edges = int((Ws["構造(参照)"][iu] > 0).sum())
    # B8 のナルモデルを各 W から作る（密度を揃えるのは両方に同じ基準で）
    full = {}
    for k, W in Ws.items():
        full[k] = match_density(W, n_edges)
        full[f"{k} / B8 ナルモデル"] = match_density(seq_gap_profile_W(W), n_edges)

    pos = [q for q in cov.index if q in idx and q not in set(face)]
    ki = np.array([idx[q] for q in pos])
    print(f"ソース = 結合面 {len(face)} 残基（一様シンク = 冷浴）")
    print(f"評価 {len(pos)} 残基（Lehner の変異位置 312–377 からソースを除く）")
    print(f"config {CFG.hash()} / 密度 上三角 {n_edges} 本\n")

    # 計算だけで作れる共変量（予測に使う。実験値を含まない）
    comp_covs = [d_src[ki], dist_lig[ki], entropy[ki], None, cov.loc[pos, "rSASA_1be9"].to_numpy(float)]

    scores: dict[str, np.ndarray] = {}
    resids: dict[str, np.ndarray] = {}
    for wname, W in full.items():
        P = g.pinv_laplacian(g.laplacian(W))
        hub = hubness_field(W, P)
        phi = g.potential(P, fi, sink=None)
        I = g.node_currents(g.edge_currents(W, phi))
        cond = I / (I.sum() or 1) - hub / (hub.sum() or 1)
        deg = W.sum(1)
        scores[wname] = (cond, I, deg)
        cc = [c if c is not None else deg[ki] for c in comp_covs]
        resids[wname] = residualize(cond[ki], cc)

    # ---------------- (I) 予測：名指しする残基 ----------------
    print("=" * 84)
    print("### (I) 予測 ── 計算共変量で説明できない超過分（実験値を一切使わない）")
    print("=" * 84)
    print("共変量: ソース距離・リガンド距離・保存度・次数・rSASA（5 本、順位回帰）")
    print("◎ = Lehner の主要アロステリック部位 8 個（事後の観察、探索的）\n")
    for wname in full:
        r = resids[wname]
        top = np.argsort(-r)[:8]
        tag = "  ".join(
            f"{'◎' if pos[i] in LEHNER_ALLO else ''}{pos[i]}" for i in top
        )
        hit = sum(1 for i in top if pos[i] in LEHNER_ALLO)
        n_allo = sum(1 for q in pos if q in LEHNER_ALLO)
        # 超幾何（探索的）
        pv = stats.hypergeom.sf(hit - 1, len(pos), n_allo, 8) if hit else 1.0
        print(f"  {wname:<22} 残差上位8: {tag}")
        print(f"  {'':<22} 主要部位 {hit}/8 個（評価 {len(pos)} 中 {n_allo} 個）"
              f" 期待 {n_allo * 8 / len(pos):.1f} 個  超幾何 p = {pv:.3g}")

    # ---------------- (II) 検定：Lehner との照合 ----------------
    for yname, yser in Y.items():
        y = yser.reindex(pos).to_numpy(float)
        print("\n" + "=" * 84)
        print(f"### (II) 検定 ── 6 共変量を同時制御（B5 ΔΔG_fold を追加）／結果 {yname}")
        print("=" * 84)
        print(f"{'W':<22}{'score':<12}{'生ρ':>8}{'ΔR²':>9}{'p':>10}{'n':>5}")
        for wname in full:
            cond, I, deg = scores[wname]
            controls = {
                "B0a ソース距離": d_src[ki],
                "B0b リガンド距離": dist_lig[ki],
                "B1 保存度": entropy[ki],
                "B5 ΔΔG_fold": ddg_fold.reindex(pos).to_numpy(float),
                "B6 次数": deg[ki],
                "B7 rSASA": cov.loc[pos, "rSASA_1be9"].to_numpy(float),
            }
            for lab, s in (("導管スコア", cond[ki]), ("生 I_m", I[ki])):
                r = ev.controlled_regression(s, y, controls)
                rr = ev.spearman(s, y)
                rr = rr[0] if isinstance(rr, tuple) else rr
                star = ("***" if r.p_value < 0.001 else "**" if r.p_value < 0.01
                        else "*" if r.p_value < 0.05 else "")
                print(f"{wname:<22}{lab:<12}{rr:>+8.3f}{r.delta_r2:>+9.3f}"
                      f"{r.p_value:>10.3g} {star}")

    print("\n" + "=" * 84)
    print("【注意】2026-11-19 のパイロット。設定 1 つ、振っていない。")
    print(f"検出力: n={len(pos)}、共変量 6 本。80% 検出力に必要な ΔR² は 0.05–0.08。")
    print("ΔR² が小さく p が大きいのは『効果がない』ではなく『この n では判定できない』。")
    print("B8 ナルモデルの行が本物と同じ数字なら、本物は位置以上のものを持たない。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
