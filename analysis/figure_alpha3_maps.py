"""図 8 ── α3 軸を構造の上に置く（2026-11-22、user の指示。
2026-11-24 に S1 へ下げたが、実験との照合は本文の柱なので user 判断で本文に戻した）。

**なぜこの図が要るか**: 本論文で厳しい定規は α3 軸だけ（46 残基の連続した実測。
残り 2 軸は n = 10 と 12）。そしてその軸の結論は否定（共変量を同時に制御すると
ΔR² = +0.000〜+0.026、どこも非有意）。**否定は数字だけでは伝わらない**ので、
地図にして読者が自分の目で確かめられる形にする。

**新しい解析はしない。**量はすべて `pdz3_alpha3_controlled.py` と同じ作り方
（構造 W、ソース = α3 394–402、シンク = 結合面、側鎖 6.0 Å、評価 46 残基、
配列隣接の除外は掛けない ── 回帰の側は共変量で近接を統制する規約）。

**測ること（計算の前に宣言）**
  (1) ノード電流の順位 対 実測の順位の Spearman（＝生の相関。表 5 と一致するはず）
  (2) ノード電流 対 rSASA の Spearman、実測 対 rSASA の Spearman
  (3) 共変量 4 つを同時に制御した ΔR² と p（表 5 と一致するはず）

**判定（計算の前に宣言）**
  (a) 3 枚の地図が似て見え、かつ (2) の 2 つがともに強い（|ρ| > 0.4）なら、
      「計算も実測も同じ『埋もれ具合』を見ている」という本文の説明が図で裏づく。
  (b) 計算と rSASA が似ていない、あるいは実測と rSASA が似ていないなら、
      ΔR² ≈ 0 の理由は別のところにあるので、本文の説明を書き直す。

実行: python analysis/figure_alpha3_maps.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plmatd import eval as ev, graph as g  # noqa: E402
from plmatd.structure import contact_W_sidechain, sidechain_atoms  # noqa: E402
from pdz3_structure_diffusion import PDB, residue_atoms  # noqa: E402
from pilot_paths_three_ways import pdz3_sequence  # noqa: E402
from figure_experiments import XLSX, ALPHA3, show_map  # noqa: E402
from figures_p1 import CUT, save  # noqa: E402


def build() -> dict:
    """α3 軸を本文と同じ条件で組み、順位と統計を返す。"""
    _, rn = pdz3_sequence()
    idx = {r: i for i, r in enumerate(rn)}
    at, _ = sidechain_atoms(PDB, "A")
    W = contact_W_sidechain({r: at[r] for r in rn}, rn, cutoff=CUT, decay=None)

    d = pd.read_excel(XLSX)
    b = d[d.assay == "Binding"]
    cov = b.groupby("Pos")[["min_disAll_ChelixAll_byResidue", "scHAmin_ligand",
                            "rSASA_1be9"]].first()
    sub = b[b.energy_term == "dddg_delC"]
    Y = sub.groupby("Pos")["total_mean_kcal_mol"].apply(lambda v: np.abs(v).mean())

    prot, _ = residue_atoms(PDB, "A", sidechain_only=True)
    lig, _ = residue_atoms(PDB, "B", sidechain_only=False)
    lx = np.array([a for v in lig.values() for a in v])
    dist_lig = np.array([np.linalg.norm(np.array(prot[r])[:, None, :] - lx[None, :, :],
                                        axis=-1).min() for r in rn])
    src = [r for r in ALPHA3 if r in idx]
    snk = [r for r in rn if dist_lig[idx[r]] < 5.0 and r not in src]
    ends = set(src) | set(snk)
    pos = [p for p in cov.index if p in idx and p not in ends]
    ki = np.array([idx[p] for p in pos])

    P = g.pinv_laplacian(g.laplacian(W))
    phi = g.potential(P, [idx[r] for r in src], sink=[idx[r] for r in snk])
    I = g.node_currents(g.edge_currents(W, phi))[ki]

    y = Y.reindex(pos).to_numpy(float)
    C = np.column_stack([cov.loc[pos, "min_disAll_ChelixAll_byResidue"].to_numpy(float),
                         cov.loc[pos, "scHAmin_ligand"].to_numpy(float),
                         W.sum(1)[ki],
                         cov.loc[pos, "rSASA_1be9"].to_numpy(float)])
    ok = np.isfinite(y) & np.isfinite(C).all(axis=1)
    res = ev.controlled_regression(I[ok], y[ok],
                                   {f"c{j}": C[ok, j] for j in range(C.shape[1])})
    return dict(resnums=[p for p, k in zip(pos, ok) if k], source=src, sink=snk,
                I=I[ok], y=y[ok], rsasa=C[ok, 3], res=res)


def main() -> int:
    print(__doc__)
    a = build()
    n = len(a["resnums"])
    raw = spearmanr(a["I"], a["y"]).statistic
    r_cal = spearmanr(a["I"], a["rsasa"]).statistic
    r_exp = spearmanr(a["y"], a["rsasa"]).statistic
    print(f"(1) n = {n}  ρ(ノード電流, 実測) = {raw:+.3f}")
    print(f"(2) ρ(ノード電流, rSASA) = {r_cal:+.3f}   "
          f"ρ(実測, rSASA) = {r_exp:+.3f}")
    print(f"(3) ΔR² = {a['res'].delta_r2:+.3f}   p = {a['res'].p_value:.3g}")
    verdict = ("(a) 3 枚が同じ埋もれ具合を見ている ── 本文の説明が図で裏づく"
               if min(abs(r_cal), abs(r_exp)) > 0.4
               else "(b) 交絡は rSASA では説明できない ── 本文の説明を書き直す")
    print(f"判定: {verdict}")

    js = ROOT / "figures/fig7_alpha3.json"
    js.write_text(json.dumps({
        "source": a["source"], "sink": a["sink"],
        "rank_calc": {str(r): float(v) for r, v in zip(a["resnums"],
                                                       rankdata(a["I"]))},
        "rank_exp": {str(r): float(v) for r, v in zip(a["resnums"],
                                                     rankdata(a["y"]))},
        # 埋もれているほど熱い向きに揃える（露出度は小さいほど埋もれている）
        "rank_buried": {str(r): float(v) for r, v in zip(a["resnums"],
                                                         rankdata(-a["rsasa"]))},
    }, indent=1))
    subprocess.run(["pymol", "-cq", str(ROOT / "analysis/pymol/fig_alpha3_maps.py")],
                   cwd=ROOT, check=True)

    fig = plt.figure(figsize=(7.50, 2.53))
    gs = fig.add_gridspec(1, 3, wspace=0.04)
    show_map(fig.add_subplot(gs[0, 0]), "fig7_map_calc.png",
             "A  calculated node current",
             f"distal helix to ligand face,\nrank among the {n} residues")
    show_map(fig.add_subplot(gs[0, 1]), "fig7_map_exp.png",
             "B  measured binding effect",
             "deep mutational scanning,\n"
             rf"rank; $\rho$ = {raw:+.2f} vs A")
    show_map(fig.add_subplot(gs[0, 2]), "fig7_map_buried.png",
             "C  burial", "rank of buriedness;\n"
             rf"$\rho$ = {-r_cal:+.2f} vs A, {-r_exp:+.2f} vs B")
    save(fig, "Fig8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
