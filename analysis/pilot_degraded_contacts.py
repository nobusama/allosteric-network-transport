"""パイロット ── 「差は接触地図の品質だけか」を決める劣化実験（2026-11-20）。

**論理**

2026-11-20 までに確定したこと:
  1. 伝導は**接触の有無**で決まり、結合の強さでは決まらない（B2a が 3 定義で不変）
  2. だから問いは「**接触地図がどれだけ正確か**」に還元されるはず
  3. ESMC の結合は長距離接触の再現率が構造の約半分（期待比 3.6 対 7.5〜8.2）

**ここで決めること**

    本物の接触地図を、Jacobian と**同じ混同行列**（真陽性数・偽陽性数を
    配列隔たりの層ごとに一致させる）まで人工的に劣化させる。
    それで構造 W の成績が Jacobian の水準まで落ちるか。

  * **落ちる** → 差は**接触の精度だけ**。アロステリー固有の損失は無い。
    「問題は接触地図の品質に還元される」と言い切れる
  * **落ちない**（Jacobian が劣化構造より悪い）→ 接触の精度では説明できない
    **別の欠陥**が PLM の結合にある。それが何かを探す価値が出る

**劣化のやり方**

配列隔たりの層（2–5 / 6–11 / 12–23 / 24–47 / 48+）ごとに、
Jacobian の辺のうち本物の接触だった数 n_tp と、そうでない数 n_fp を数える。
劣化グラフは、同じ層から**無作為に** n_tp 本の真の接触と n_fp 本の非接触を選ぶ。
**層ごとに数を合わせるので、配列隔たりの分布（＝位置の性格）も保たれる。**
辺の総数は自動的に Jacobian と一致するので密度も揃う。

**読み出し**（Jacobian の実測値が劣化構造の分布の中に入るかを見る）
  (1) ATD 到達順序の ρ（H372 ソース）
  (2) 経路の集中度（α3 → 結合面で流れの 50% に要る本数）
  (3) Stock クラスターの中央順位
  (4) Lehner の主要部位の名指し（上位 8 の的中数）
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from plmatd import esmc, graph as g, jacobian as jac, mask as mask_mod  # noqa: E402
from pdz3_structure_diffusion import residue_atoms, PDB  # noqa: E402
from pilot_condition1 import LEHNER_ALLO, XLSX, residualize  # noqa: E402
from pilot_conduit_score import hubness_field  # noqa: E402
from pilot_paths_three_ways import (  # noqa: E402
    CFG, DEVICE, MODEL, match_density, pdz3_sequence, structure_W, structure_label,
)
from pilot_time_evolution import ATD_ORDER, OFF_PATH, SOURCE, arrival_times  # noqa: E402

R = 50
SEED = 20261120
# 除外が |i−j| ≤ 2 なので、いちばん短い層は実質 3–5（2026-11-22）
BINS = [(3, 5), (6, 11), (12, 23), (24, 47), (48, 10**6)]
ALPHA3 = list(range(394, 403))
STOCK_T = [328, 329, 330, 331, 334, 335, 337, 339, 355]  # §5.16（offset 300 で確定）


def degrade(true_E: np.ndarray, jac_E: np.ndarray, gap: np.ndarray,
            rng: np.random.Generator) -> np.ndarray:
    """真の接触地図を Jacobian と同じ層別混同行列まで劣化させた辺集合を返す。"""
    n = true_E.shape[0]
    iu = np.triu_indices(n, k=1)
    t, j, gp = true_E[iu] > 0, jac_E[iu] > 0, gap[iu]
    out = np.zeros(len(t), dtype=bool)
    for lo, hi in BINS:
        m = (gp >= lo) & (gp <= hi)
        tp = int((m & j & t).sum())          # Jacobian が当てた真の接触
        fp = int((m & j & ~t).sum())         # Jacobian の偽の接触
        pool_t = np.where(m & t)[0]
        pool_f = np.where(m & ~t)[0]
        if tp:
            out[rng.choice(pool_t, size=min(tp, len(pool_t)), replace=False)] = True
        if fp:
            out[rng.choice(pool_f, size=min(fp, len(pool_f)), replace=False)] = True
    W = np.zeros((n, n))
    W[iu] = out.astype(float)
    return W + W.T


def readouts(W: np.ndarray, ctx: dict) -> dict:
    """4 つの読み出しをまとめて返す。"""
    rn, idx, n = ctx["rn"], ctx["idx"], ctx["n"]
    out: dict[str, float] = {}

    # (1) ATD の到達順序
    ta = arrival_times(W, idx[SOURCE], 0.003)
    fin = np.isfinite(ta)
    order = np.full(n, np.nan)
    order[fin] = np.argsort(np.argsort(ta[fin])) + 1
    named = list(ATD_ORDER)
    ours = np.array([order[idx[r]] for r in named])
    ok = np.isfinite(ours)
    out["rho_ATD"] = (spearmanr(np.array([ATD_ORDER[r] for r in named])[ok], ours[ok]).statistic
                      if ok.sum() >= 3 else np.nan)
    out["rank_Y392"] = float(order[idx[OFF_PATH]])

    # (2) 経路の集中度（α3 → 結合面）
    P = g.pinv_laplacian(g.laplacian(W))
    phi = g.potential(P, ctx["si"], sink=ctx["ti"])
    F = g.edge_currents(W, phi)
    paths = g.decompose_flow(F, phi, ctx["si"], ctx["ti"], min_fraction=1e-4, max_paths=2000)
    if paths:
        tot = sum(p.flow for p in paths)
        out["n50"] = float(np.searchsorted(
            np.cumsum([p.flow for p in paths]) / tot, 0.5) + 1)
        out["n_paths"] = float(len(paths))
    else:
        out["n50"] = out["n_paths"] = np.nan

    # (3)(4) 冷浴の導管スコア
    Pb = P
    hub = hubness_field(W, Pb)
    I = g.node_currents(g.edge_currents(W, g.potential(Pb, ctx["fi"], sink=None)))
    cond = I / (I.sum() or 1) - hub / (hub.sum() or 1)
    keep = [i for i in range(n) if rn[i] not in set(ALPHA3)]
    pos_k = {rn[i]: k for k, i in enumerate(keep)}
    # α3 ソース・結合面シンクの I_m で Stock 標的の順位
    I2 = g.node_currents(F)
    o2 = np.argsort(np.argsort(-I2[keep])) + 1
    out["stock_median"] = float(np.median([o2[pos_k[r]] for r in STOCK_T if r in pos_k]))
    # Lehner の名指し（計算共変量で残差化）
    ki = ctx["ki"]
    res = residualize(cond[ki], [c if c is not None else W.sum(1)[ki] for c in ctx["covs"]])
    top = np.argsort(-res)[:8]
    out["lehner_hits"] = float(sum(1 for i in top if ctx["pos"][i] in LEHNER_ALLO))
    return out


def build_context():
    """準備（配列・W・共変量）を 1 か所にまとめる。

    2026-11-21 に `main()` の前半をそのまま関数に切り出した（挙動は変えていない）。
    図を描く `analysis/figures_p1.py` から同じ準備を再利用するため。
    """
    seq, rn = pdz3_sequence()
    idx = {r: i for i, r in enumerate(rn)}
    n = len(rn)
    i_, j_ = np.indices((n, n))
    gap = np.abs(i_ - j_)

    prot, ca = residue_atoms(PDB, "A", sidechain_only=True)
    lig, _ = residue_atoms(PDB, "B", sidechain_only=False)
    X = np.array([ca[r] for r in rn])
    lx = np.array([a for v in lig.values() for a in v])
    dist_lig = np.array([np.linalg.norm(np.array(prot[r])[:, None, :] - lx[None, :, :],
                                        axis=-1).min() for r in rn])
    face = [r for r in rn if dist_lig[idx[r]] < 5.0]
    a3 = [r for r in ALPHA3 if r in idx]
    si = [idx[r] for r in a3]
    ti = [idx[r] for r in face if r not in set(a3)]
    fi = [idx[r] for r in face]

    backend = esmc.ESMCBackend(MODEL, device=DEVICE)
    with np.load(ROOT / "cache/J" / f"{MODEL}_pdz3_1be9A_{DEVICE}.npz",
                 allow_pickle=False) as z:
        assert str(z["sequence"]) == seq
        Wj_raw = jac.jacobian_to_W(z["J"].astype(np.float32), CFG)
    Wm_raw = mask_mod.mask_to_W(backend, seq, CFG, batch_size=20)
    # 2026-11-22 の訂正: 真の接触地図にも PLM と同じ配列隣接の除外を掛ける。
    # 掛けないと、劣化グラフは**隔たり 2 の接触を持てるのに PLM は構築上持てない**という
    # 非対称が残り、鎖に沿って自明に伝わる辺の分だけ劣化側が有利／不利に振れる。
    # 層別の混同行列を揃えるという設計はそのままで、母集団を同じ条件に揃えるだけ。
    from pilot_ladder_matched import excl as _excl
    Wt = _excl(structure_W(rn), rn, CFG.backbone_exclude)
    iu = np.triu_indices(n, k=1)
    n_edges = int((Wt[iu] > 0).sum())
    Wj = match_density(Wj_raw, n_edges)
    Wm = match_density(Wm_raw, n_edges)

    d = pd.read_excel(XLSX)
    bind = d[d.assay == "Binding"]
    cov = bind.groupby("Pos")[["scHAmin_ligand", "rSASA_1be9"]].first()
    lg = backend.logits([seq], batch_size=1)[0]
    pr = np.exp(lg - lg.max(axis=1, keepdims=True))
    pr /= pr.sum(axis=1, keepdims=True)
    entropy = -(pr * np.log(pr + 1e-12)).sum(axis=1)
    pos = [q for q in cov.index if q in idx and q not in set(face)]
    ki = np.array([idx[q] for q in pos])
    d_src = np.min(np.linalg.norm(X[:, None] - X[None, fi], axis=-1), axis=1)
    covs = [d_src[ki], dist_lig[ki], entropy[ki], None,
            cov.loc[pos, "rSASA_1be9"].to_numpy(float)]

    ctx = dict(rn=rn, idx=idx, n=n, si=si, ti=ti, fi=fi, ki=ki, pos=pos, covs=covs)
    return ctx, Wt, Wj, Wm, gap, n_edges


def main() -> int:
    print(__doc__)
    print("=" * 92)
    ctx, Wt, Wj, Wm, gap, n_edges = build_context()
    rn, idx, n = ctx["rn"], ctx["idx"], ctx["n"]
    iu = np.triu_indices(n, k=1)

    print(f"構造 W の定義: {structure_label()} / 上三角 {n_edges} 本 / config {CFG.hash()}")
    print(f"劣化は R = {R} 回 / seed = {SEED}\n")

    # ---- 混同行列（何を一致させるか） ----
    tE, jE, mE = Wt[iu] > 0, Wj[iu] > 0, Wm[iu] > 0
    gp = gap[iu]
    print("=" * 92)
    print("### 合わせる混同行列（配列隔たりの層ごと）")
    print("=" * 92)
    print(f"{'層 |i−j|':>10}{'真の接触':>10}{'Jac の辺':>10}{'うち真':>8}{'うち偽':>8}"
          f"{'再現率':>8}{'精度':>8}")
    for lo, hi in BINS:
        m = (gp >= lo) & (gp <= hi)
        nt = int((m & tE).sum())
        nj = int((m & jE).sum())
        tp = int((m & jE & tE).sum())
        fp = nj - tp
        lab = f"{lo}–{hi}" if hi < 10**6 else f"{lo}+"
        print(f"{lab:>10}{nt:>10}{nj:>10}{tp:>8}{fp:>8}"
              f"{tp / nt if nt else float('nan'):>8.2f}"
              f"{tp / nj if nj else float('nan'):>8.2f}")
    print()

    # ---- 実測 ----
    print("=" * 92)
    print("### 実測 vs 劣化構造の分布")
    print("=" * 92)
    base = {"構造(真)": readouts(Wt, ctx), "Jacobian": readouts(Wj, ctx),
            "W^mask": readouts(Wm, ctx)}
    rng = np.random.default_rng(SEED)
    deg = [readouts(degrade(Wt, Wj, gap, rng), ctx) for _ in range(R)]

    keys = [("rho_ATD", "ρ(ATD) 到達順序", "+.2f"),
            ("rank_Y392", "経路外 Y392 の順位", ".0f"),
            ("n50", "流れの 50% に要る経路数", ".0f"),
            ("n_paths", "経路の総数", ".0f"),
            ("stock_median", "Stock 標的の中央順位", ".0f"),
            ("lehner_hits", "Lehner 名指しの的中（上位8）", ".0f")]
    print(f"{'読み出し':<28}{'構造(真)':>10}{'劣化 平均±SD':>18}{'Jacobian':>10}"
          f"{'経験順位':>10}{'判定':>26}")
    print("  " + "-" * 100)
    for k, lab, fmt in keys:
        v = np.array([x[k] for x in deg], dtype=float)
        v = v[np.isfinite(v)]
        jv = base["Jacobian"][k]
        tv = base["構造(真)"][k]
        lo, hi = (np.percentile(v, 5), np.percentile(v, 95)) if v.size else (np.nan, np.nan)
        inside = v.size and lo <= jv <= hi
        verdict = "劣化で説明できる" if inside else (
            "Jacobian は劣化より悪い" if v.size and jv < lo else
            "Jacobian は劣化より良い")
        # 順位系は小さいほど良いので向きを直す
        if k in ("rank_Y392", "stock_median", "n50", "n_paths"):
            verdict = "劣化で説明できる" if inside else (
                "Jacobian は劣化より良い" if jv < lo else "Jacobian は劣化より悪い")
        # 経験順位 ── 平均±SD だけでは「中央にいるのか端にいるのか」が分からない
        # （2026-11-22、外部査読の指摘）。劣化のうち Jacobian 以下の割合。
        frac = float((v <= jv).mean()) if v.size else float("nan")
        print(f"{lab:<28}{format(tv, fmt):>10}"
              f"{f'{v.mean():.2f} ± {v.std():.2f}':>18}{format(jv, fmt):>10}"
              f"{frac:>10.2f}{verdict:>26}")
        # 補足表のための生の数字（中央値・5–95%・最小最大）。外部査読の要求 1.1
        print(f"    TSV\t{os.environ.get('PLMATD_STRUCT', 'sc5.5')}\t{k}\t"
              f"{tv:.4f}\t{jv:.4f}\t{np.median(v):.4f}\t{lo:.4f}\t{hi:.4f}\t"
              f"{v.min():.4f}\t{v.max():.4f}\t{frac:.3f}")
    print(f"\n  劣化分布の 5–95 パーセンタイルに Jacobian が入れば「接触の品質で説明できる」。")
    print(f"  経験順位 = 劣化 {R} 個のうち Jacobian 以下の割合（0.5 なら分布のまん中）。")

    print("\n" + "=" * 92)
    print("【注意】2026-11-20 のパイロット。設定 1 つ、振っていない。")
    print("劣化は配列隔たりの層ごとに真陽性数・偽陽性数を一致させている（位置の性格も保つ）。")
    print("W^mask の参考値: " + ", ".join(
        f"{lab}={format(base['W^mask'][k], fmt)}" for k, lab, fmt in keys))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
