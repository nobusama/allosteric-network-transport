"""α3 軸で接触グラフと言語モデルのグラフを同一モデルに入れる（事後の追加、2026-12-25）。

**なぜ要るか（外部指摘、2026-12-25）**

`diag_alpha3_plmw.py` は 2 つのグラフの ΔR² を**別々の回帰**から出して並べている。
**並べることは「差の検定」ではない。** 区別すべき量が 2 つある:

  (A) **それぞれの独自の説明力** ── 両方を入れたモデルで、相手を統制したうえで
      自分を最後に足したときの ΔR²（入れ子 F）。共有する分が落ちる。
  (B) **両者の差そのものの検定** ── ΔR²(言語モデル) − ΔR²(接触) が 0 と区別できるか。
      これは入れ子でないモデルどうしの比較なので F 検定にならない。
      **残基を単位としたブートストラップで差の信頼区間を出す。**

**測ることと読み方（走らせる前に宣言する）**

  * (A) で**両方とも残る**なら、2 つのグラフは別々の情報を持っている。
    **言語モデルだけ残る**なら、接触グラフの寄与は言語モデルに含まれる。
  * (B) の 95% 区間が 0 をまたぐなら、**差があるとは言えない** ──
    「言語モデルの方が良い」とは書けない。n = 46 なのでまたぐ方に賭ける。
  * **どちらに転んでも、事後の追加であることと偏相関が負であることは併記する。**

偏相関は `ev.controlled_regression` と同じ定義（ランク変換した残差どうしの Pearson）。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from plmatd import eval as ev, graph as g, jacobian as jac  # noqa: E402
from pdz3_structure_diffusion import residue_atoms, PDB  # noqa: E402
from pilot_paths_three_ways import (  # noqa: E402
    CFG, DEVICE, MODEL, STRUCT_MODE, match_density, pdz3_sequence, structure_W,
    structure_label,
)

XLSX = ROOT / "data/pdz3/hidalgo2026/Suppl_table_energies.xlsx"
ALPHA3 = list(range(394, 403))
B = int(os.environ.get("PLMATD_B", "2000"))
SEED = 20261225


def cut_key() -> int:
    return 780 if STRUCT_MODE == "ca" else int(round(float(STRUCT_MODE[2:]) * 100))


def r2(y: np.ndarray, X: np.ndarray) -> float:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - float(res @ res) / tot if tot else float("nan")


def design(cols: list[np.ndarray]) -> np.ndarray:
    return np.column_stack([np.ones(len(cols[0]))] + [rankdata(c) for c in cols])


def main() -> int:
    d = pd.read_excel(XLSX)
    b = d[d.assay == "Binding"]
    cov = b.groupby("Pos")[["min_disAll_ChelixAll_byResidue", "scHAmin_ligand",
                            "rSASA_1be9"]].first()
    Ys = {}
    for key, term in (("Y_C", "dddg_delC"), ("Y_1st", "ddg_NpdzC")):
        sub = b[b.energy_term == term]
        if len(sub):
            Ys[key] = sub.groupby("Pos")["total_mean_kcal_mol"].apply(
                lambda v: np.abs(v).mean())

    prot, ca = residue_atoms(PDB, "A", sidechain_only=True)
    lig, _ = residue_atoms(PDB, "B", sidechain_only=False)
    rn = sorted(ca)
    n = len(rn)
    idx = {r: i for i, r in enumerate(rn)}
    lx = np.array([a for v in lig.values() for a in v])
    dl = np.array([np.linalg.norm(np.array(prot[r])[:, None, :] - lx[None, :, :],
                                  axis=-1).min() for r in rn])
    src = [r for r in ALPHA3 if r in idx]
    snk = [r for r in rn if dl[idx[r]] < 5.0 and r not in src]
    si = [idx[r] for r in src]
    ks = [idx[r] for r in snk]
    pos = [p for p in cov.index if p in idx and p not in set(src) | set(snk)]
    ki = np.array([idx[p] for p in pos])

    seq, rn_seq = pdz3_sequence()
    assert rn_seq == rn
    with np.load(ROOT / "cache/J" / f"{MODEL}_pdz3_1be9A_{DEVICE}.npz",
                 allow_pickle=False) as z:
        assert str(z["sequence"]) == seq
        Wj_raw = jac.jacobian_to_W(z["J"].astype(np.float32), CFG)
    Ws_raw = structure_W(rn)
    iu = np.triu_indices(n, k=1)
    n_edges = int((Ws_raw[iu] > 0).sum())
    Wj = match_density(Wj_raw, n_edges)
    Wst = match_density(Ws_raw, n_edges)

    def phi_of(W):
        P = g.pinv_laplacian(g.laplacian(W))
        return g.potential(P, si, sink=ks)

    phi_j, phi_s = phi_of(Wj)[ki], phi_of(Wst)[ki]
    deg_j, deg_s = Wj.sum(1)[ki], Wst.sum(1)[ki]

    print(f"構造 W = {structure_label()} / 辺 {n_edges} 本 / 評価 {len(pos)} 残基"
          f" / ブートストラップ B = {B} / seed = {SEED} / cut_key = {cut_key()}")
    print("偏相関はランク変換した残差どうしの Pearson（入れ子 F と同じ定義）")
    print(f"φ(接触) と φ(言語モデル) の Spearman = "
          f"{spearmanr(phi_s, phi_j).statistic:+.3f}\n")

    base_cols = [cov.loc[pos, "min_disAll_ChelixAll_byResidue"].to_numpy(float),
                 cov.loc[pos, "scHAmin_ligand"].to_numpy(float),
                 cov.loc[pos, "rSASA_1be9"].to_numpy(float)]

    for yk, yser in Ys.items():
        y = yser.reindex(pos).to_numpy(float)
        m = np.isfinite(y)
        for v in base_cols + [phi_j, phi_s, deg_j, deg_s]:
            m &= np.isfinite(v)
        yy = rankdata(y[m])
        bc = [c[m] for c in base_cols]
        pj, ps = phi_j[m], phi_s[m]
        dj, ds = deg_j[m], deg_s[m]
        N = int(m.sum())

        # 次数は「その W 自身のもの」なので、両方入れるモデルでは両方の次数を入れる
        X_ctrl = design(bc + [dj, ds])
        X_j = design(bc + [dj, ds, pj])
        X_s = design(bc + [dj, ds, ps])
        X_both = design(bc + [dj, ds, pj, ps])
        R2c, R2j, R2s, R2b = (r2(yy, X_ctrl), r2(yy, X_j), r2(yy, X_s), r2(yy, X_both))

        print("=" * 92)
        print(f"### {yk}   n = {N}   共変量 5（距離 2・rSASA・次数 2）")
        print("=" * 92)
        print(f"  R²(共変量のみ) = {R2c:.4f}")
        print(f"  (A) 単独で足したとき   言語モデル ΔR² {R2j - R2c:+.4f}"
              f"   接触 ΔR² {R2s - R2c:+.4f}")
        print(f"  (A) 相手を統制して足す 言語モデル ΔR² {R2b - R2s:+.4f}"
              f"   接触 ΔR² {R2b - R2j:+.4f}   （両方入れて R² {R2b:.4f}）")
        for lab, Xr, Xf in (("言語モデルを最後に", X_s, X_both),
                            ("接触を最後に", X_j, X_both)):
            dR = r2(yy, Xf) - r2(yy, Xr)
            df2 = N - (Xf.shape[1] - 1) - 1
            F = df2 * dR / (1 - r2(yy, Xf))
            from scipy.stats import f as fdist
            print(f"    {lab:<12} F = {F:6.3f}  p = {fdist.sf(F, 1, df2):.4g}"
                  f"  (df2 = {df2})")

        # (B) 差のブートストラップ（残基を単位に復元抽出）
        rng = np.random.default_rng([SEED, cut_key(), 2])
        diffs = np.empty(B)
        for i in range(B):
            s_ = rng.integers(0, N, N)
            yb = rankdata(y[m][s_])
            bb = [c[s_] for c in bc]
            Xc = design(bb + [dj[s_], ds[s_]])
            dj_ = r2(yb, design(bb + [dj[s_], ds[s_], pj[s_]])) - r2(yb, Xc)
            ds_ = r2(yb, design(bb + [dj[s_], ds[s_], ps[s_]])) - r2(yb, Xc)
            diffs[i] = dj_ - ds_
        obs = (R2j - R2c) - (R2s - R2c)
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        pb = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
        print(f"  (B) 差 ΔR²(言語モデル) − ΔR²(接触) = {obs:+.4f}")
        print(f"      ブートストラップ 95% 区間 [{lo:+.4f}, {hi:+.4f}]"
              f"   両側 p ≈ {pb:.3g}   → 0 を"
              f"{'またぐ（差があるとは言えない）' if lo <= 0 <= hi else 'またがない'}")

        # 偏相関（両方入れたモデルのもと）
        for lab, s_ in (("言語モデル", pj), ("接触", ps)):
            other = ps if lab == "言語モデル" else pj
            X = design(bc + [dj, ds, other])
            rs = rankdata(s_) - X @ np.linalg.lstsq(X, rankdata(s_), rcond=None)[0]
            ry = yy - X @ np.linalg.lstsq(X, yy, rcond=None)[0]
            print(f"      偏相関（相手も統制）{lab:<8} {pearsonr(rs, ry).statistic:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
