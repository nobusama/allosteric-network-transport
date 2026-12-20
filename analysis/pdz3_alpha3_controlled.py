"""α3 → 結合面の拡散を、Lehner 2026 の**連続値**と統制つきで照合する。

前版（`pdz3_alpha3.py`）の問題:
  ソース・シンクとその隣接を除いた結果、陽性が 3〜4 個しか残らず AUROC がノイズになった。

解決:
  **除外をやめて統制に置き換える。** 二値ラベルではなく Supplementary Data 2 の
  残基ごとの連続値を結果変数にし、Lehner 自身が付けている共変量で統制する。

結果変数（assay = Binding、残基ごとに |ΔΔG| の平均を取る）:
  Y_C   `dddg_delC`   α3（C 側）を削ったときの結合エネルギーの変化
                      = **その残基の効果がどれだけ α3 に依存しているか**。
                        α3 → 結合面の拡散と向きが一致する、最も直接の照合先
  Y_1st `ddg_NpdzC`   全長構築体での 1 次の結合エネルギー変化（主要アロステリー）

共変量（すべて Lehner 自身の列。こちらで作り直さない）:
  B0a `min_disAll_ChelixAll_byResidue`  α3 までの距離
  B0b `scHAmin_ligand`                  リガンドまでの側鎖重原子距離
  B6  こちらで計算した重み付き次数（Lehner にはない項）
  SASA `rSASA_1be9`                     溶媒露出度（埋もれている残基ほど効果が出やすい交絡）

主張の形（§5.3）: これらを**同時に制御しても** I_m に説明力が残るか。
構造 W のみ（ESMC は使っていない）。PLM-W が超えるべき基準線を作るのが目的。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from plmatd import graph as g, eval as ev  # noqa: E402
from plmatd.structure import contact_W  # noqa: E402
from pilot_paths_three_ways import structure_W, structure_label  # noqa: E402
from pdz3_structure_diffusion import residue_atoms, PDB  # noqa: E402

XLSX = ROOT / "data/pdz3/hidalgo2026/Suppl_table_energies.xlsx"
ALPHA3 = list(range(394, 403))

# ---------------- 実験データ ----------------
d = pd.read_excel(XLSX)
b = d[d.assay == "Binding"]
cov_cols = ["min_disAll_ChelixAll_byResidue", "scHAmin_ligand",
            "rSASA_1be9", "binding_interfase"]
cov = b.groupby("Pos")[cov_cols[:3]].first()
cov["interface"] = b.groupby("Pos")["binding_interfase"].first().astype(float)

Y = {}
for key, term in (("Y_C (dddg_delC)", "dddg_delC"),
                  ("Y_1st (ddg_NpdzC)", "ddg_NpdzC")):
    sub = b[b.energy_term == term]
    if len(sub):
        Y[key] = sub.groupby("Pos")["total_mean_kcal_mol"].apply(
            lambda v: np.abs(v).mean())

print(f"実験: Binding の energy_term = {sorted(b.energy_term.unique())}")
print(f"残基数 {len(cov)}  （{cov.index.min()}–{cov.index.max()}）")

# ---------------- 構造とグラフ ----------------
prot, ca = residue_atoms(PDB, "A", sidechain_only=True)
lig, _ = residue_atoms(PDB, "B", sidechain_only=False)
rn = sorted(ca)
idx = {r: i for i, r in enumerate(rn)}
X = np.array([ca[r] for r in rn])
lx = np.array([a for v in lig.values() for a in v])
dist_lig = np.array([np.linalg.norm(np.array(prot[r])[:, None, :] - lx[None, :, :],
                                    axis=-1).min() for r in rn])
W = structure_W(rn)
P = g.pinv_laplacian(g.laplacian(W))
deg = W.sum(1)

src = [r for r in ALPHA3 if r in idx]
snk = [r for r in rn if dist_lig[idx[r]] < 5.0 and r not in src]
phi = g.potential(P, [idx[r] for r in src], sink=[idx[r] for r in snk])
I = g.node_currents(g.edge_currents(W, phi))

# ---------------- 評価対象: ソース・シンク「そのもの」だけ除く ----------------
# 配列隣接 ±1 の除外はやめる。隣接であることは共変量（α3 距離・リガンド距離）で
# 統制できるので、陽性をわざわざ捨てる理由がない。
ends = set(src) | set(snk)
pos = [p for p in cov.index if p in idx and p not in ends]
print(f"評価対象 {len(pos)} 残基（ソース {len(src)} とシンク {len(snk)} そのものだけ除外）")

ki = np.array([idx[p] for p in pos])
score_Im = I[ki]
score_phi = phi[ki]
controls = {
    "B0a α3距離": cov.loc[pos, "min_disAll_ChelixAll_byResidue"].to_numpy(float),
    "B0b リガンド距離": cov.loc[pos, "scHAmin_ligand"].to_numpy(float),
    "B6 次数": deg[ki],
    "rSASA": cov.loc[pos, "rSASA_1be9"].to_numpy(float),
}

# ---------------- 主解析 ----------------
for yname, yser in Y.items():
    y = yser.reindex(pos).to_numpy(float)
    ok = np.isfinite(y)
    for k, v in controls.items():
        ok &= np.isfinite(v)
    if ok.sum() < 15:
        print(f"\n### {yname}: 有効 {ok.sum()} 残基しかないので飛ばす")
        continue
    print("\n" + "=" * 70)
    print(f"### 結果変数 {yname}   有効 {ok.sum()} 残基")
    print("=" * 70)
    yy = y[ok]
    cc = {k: v[ok] for k, v in controls.items()}
    print("  単独の Spearman:")
    for k, v in (("I_m", score_Im[ok]), ("φ", score_phi[ok]), *cc.items()):
        _r = ev.spearman(v, yy)
        _r = _r[0] if isinstance(_r, tuple) else _r
        print(f"    {k:16s} {_r:+.3f}")
    for sname, s in (("I_m", score_Im[ok]), ("φ", score_phi[ok])):
        r = ev.controlled_regression(s, yy, cc)
        star = " ***" if r.p_value < 0.001 else (" **" if r.p_value < 0.01 else
                                                 (" *" if r.p_value < 0.05 else ""))
        print(f"\n  統制つき（4 共変量を同時に制御）  スコア = {sname}")
        print(f"    R²(共変量のみ) = {r.r2_controls:.3f}  →  R²(＋{sname}) = {r.r2_full:.3f}"
              f"   ΔR² = {r.delta_r2:+.3f}")
        print(f"    F = {r.f_stat:.2f}   p = {r.p_value:.3g}{star}   n = {r.n}")
