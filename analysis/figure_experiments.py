"""図 8 ── 実験との照合を 1 枚にする（2026-11-22、user の指示「実験との比較の図が必要」）。

本文の 4 節（`Moving the source: three perturbation experiments`）は**表と数字だけ**で、
論文で唯一「外の測定」と接する部分に図が無かった。ここはその 3 軸を並べるだけで、
**新しい解析はしない** ── 数値は `pdz3_alpha3_controlled.py` と `pdz3_dmc_sources.py` の
再計算で、表 5 と一致することを走らせるたびに確かめる。

  A  α3 → 結合面 ／ 深部変異スキャン（n = 46）
     **共変量で残差化したあと**の散布図（added-variable plot）。ΔR² と p を添える。
     「統制すると何も残らない」を目で見える形にする
  B  His372 → 一様 ／ Chi 2008 の 2 重変異サイクル（n = 10）
     φ と ΔΔΔG。生の ρ と、距離を統制した ρ を併記
  C  リガンド接触 → 一様 ／ Laursen 2020 の 2 重変異サイクル（n = 12）
     同じ軸。**ここだけ共変量を足すと相関が上がる**

n が 10 と 12 の軸では p 値を出さない（§5.37 の規律）。グラフは凍結 config の
Jacobian と、参照としての構造 W。接触閾値は他の図と同じ表示上の 6.0 Å。

実行: python analysis/figure_experiments.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plmatd import eval as ev, graph as g, jacobian as jac  # noqa: E402
from plmatd.structure import contact_W_sidechain, sidechain_atoms  # noqa: E402
from pdz3_structure_diffusion import PDB, residue_atoms  # noqa: E402
from pilot_paths_three_ways import (  # noqa: E402
    CFG, DEVICE, MODEL, match_density, pdz3_sequence,
)
from pdz3_dmc_sources import (  # noqa: E402
    P_MINUS_2, lehner_rsasa, ligand_source, load_chi, load_laursen,
    min_sidechain_distance, partial_spearman,
)
from figures_p1 import CUT, save  # noqa: E402

XLSX = ROOT / "data/pdz3/hidalgo2026/Suppl_table_energies.xlsx"
ALPHA3 = list(range(394, 403))
SOURCE = 372
C_PLM = "#2f4f6f"
C_STR = "#b06a00"


def graphs(rn: list[int]) -> dict[str, np.ndarray]:
    seq, rn2 = pdz3_sequence()
    assert rn2 == rn
    # **配列隣接の除外はここでは掛けない。** 実験と照合する回帰（§4 の 3 軸）は
    # 構造 W をそのまま使っており、除外を掛けるのは到達順序・ナルモデル・密度を
    # 揃える比較の側だけ。図は報告した解析をそのまま再現する。
    at, _ = sidechain_atoms(PDB, "A")
    Wc = contact_W_sidechain({r: at[r] for r in rn}, rn, cutoff=CUT, decay=None)
    ne = int((np.triu(Wc) > 0).sum())
    with np.load(ROOT / "cache/J" / f"{MODEL}_pdz3_1be9A_{DEVICE}.npz",
                 allow_pickle=False) as z:
        assert str(z["sequence"]) == seq
        Wj = match_density(jac.jacobian_to_W(z["J"].astype(np.float32), CFG), ne)
    return {"language model": Wj, "structure": match_density(Wc, ne)}


def residualise(v: np.ndarray, C: np.ndarray) -> np.ndarray:
    """順位に直してから共変量を線形に除く（controlled_regression と同じ前処理）."""
    from scipy import stats as st
    r = st.rankdata(v)
    A = np.column_stack([np.ones(len(r))] + [st.rankdata(C[:, j])
                                             for j in range(C.shape[1])])
    return r - A @ np.linalg.lstsq(A, r, rcond=None)[0]


def axis_alpha3(ax, Ws: dict[str, np.ndarray], rn: list[int], idx: dict[int, int]):
    """A ── α3 → 結合面、深部変異スキャン。共変量で残差化した散布図。"""
    d = pd.read_excel(XLSX)
    b = d[d.assay == "Binding"]
    cov = b.groupby("Pos")[["min_disAll_ChelixAll_byResidue", "scHAmin_ligand",
                            "rSASA_1be9"]].first()
    sub = b[b.energy_term == "dddg_delC"]
    Y = sub.groupby("Pos")["total_mean_kcal_mol"].apply(lambda v: np.abs(v).mean())

    prot, ca = residue_atoms(PDB, "A", sidechain_only=True)
    lig, _ = residue_atoms(PDB, "B", sidechain_only=False)
    lx = np.array([a for v in lig.values() for a in v])
    dist_lig = np.array([np.linalg.norm(np.array(prot[r])[:, None, :] - lx[None, :, :],
                                        axis=-1).min() for r in rn])
    src = [r for r in ALPHA3 if r in idx]
    snk = [r for r in rn if dist_lig[idx[r]] < 5.0 and r not in src]
    ends = set(src) | set(snk)
    pos = [p for p in cov.index if p in idx and p not in ends]
    ki = np.array([idx[p] for p in pos])

    W = Ws["structure"]                     # 本文が報告しているのは構造 W の基準線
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
    rx = residualise(I[ok], C[ok])
    ry = residualise(y[ok], C[ok])
    raw = spearmanr(I[ok], y[ok]).statistic
    print(f"A α3 軸: n = {int(ok.sum())}, 生の ρ = {raw:+.3f}, "
          f"ΔR² = {res.delta_r2:+.3f}, p = {res.p_value:.3g}")

    ax.axhline(0, color="#d8dde3", lw=0.5, zorder=0)
    ax.axvline(0, color="#d8dde3", lw=0.5, zorder=0)
    ax.scatter(rx, ry, s=11, color=C_STR, lw=0, alpha=0.8, zorder=3)
    ax.set_xlabel("node current, residualised", fontsize=9)
    ax.set_ylabel("binding effect, residualised", fontsize=9)
    ax.set_title("A  distal helix", fontsize=9.5, loc="left", pad=4)
    ax.text(0.0, -0.34,
            f"n = {int(ok.sum())}, raw $\\rho$ = {raw:+.2f}\n"
            f"$\\Delta R^2$ = {res.delta_r2:+.3f}, p = {res.p_value:.2f}\n"
            "no significant contribution\nbeyond the covariates",
            transform=ax.transAxes, fontsize=8, color="#55657a", va="top",
            linespacing=1.5)
    return int(ok.sum())


def axis_dmc(ax, title: str, meas: pd.DataFrame, src_res: list[int],
             Ws: dict[str, np.ndarray], rn: list[int], idx: dict[int, int],
             note: str):
    """B・C ── 2 重変異サイクル。φ 対 ΔΔΔG、生と統制つきの ρ を併記。"""
    m = meas[meas["resnum"].isin(rn) & ~meas["resnum"].isin(src_res)]
    m = m[np.isfinite(m["Y_main"])]
    res_list = m["resnum"].tolist()
    jj = [idx[r] for r in res_list]
    si = [idx[r] for r in src_res]
    y = m["Y_main"].to_numpy(float)
    dist = np.array([min_sidechain_distance(rn, src_res)[r] for r in res_list])
    rs_all = lehner_rsasa()
    rs = np.array([rs_all.get(r, np.nan) for r in res_list])

    out = {}
    for name, W in Ws.items():
        P = g.pinv_laplacian(g.laplacian(W))
        phi = g.potential(P, si)[jj]
        deg = W.sum(1)[jj]
        out[name] = dict(phi=phi,
                         raw=spearmanr(phi, y).statistic,
                         pd_=partial_spearman(phi, y, dist),
                         pdd=partial_spearman(phi, y, dist, deg),
                         pdr=partial_spearman(phi, y, dist, rs))
    o = out["language model"]
    print(f"{title}: n = {len(y)}, 言語モデル φ: raw {o['raw']:+.3f}, "
          f"|dist {o['pd_']:+.3f}, |d+deg {o['pdd']:+.3f}, |d+rSASA {o['pdr']:+.3f}; "
          f"構造 raw {out['structure']['raw']:+.3f}")

    ax.scatter(o["phi"], y, s=16, color=C_PLM, lw=0, alpha=0.85, zorder=3)
    # 既定は点の右上。近接して重なる番号だけ個別にずらす（2026-12-14、外部監査）。
    # 位置だけの調整で、描く点も数値も変えない。
    nudge = {386: (3, -11), 390: (3, 4), 322: (-24, -4), 335: (4, 2), 353: (-24, -5),
             354: (3, 4), 338: (4, -2), 330: (-26, 1), 334: (4, -11)}
    for r, x, yy in zip(res_list, o["phi"], y):
        ax.annotate(str(r), (x, yy), xytext=nudge.get(int(r), (3, 3)),
                    textcoords="offset points", fontsize=8, color="#55657a")
    ax.set_xlabel(r"stationary potential $\varphi$", fontsize=9)
    ax.set_ylabel(r"coupling $\Delta\Delta\Delta G$ (kcal mol$^{-1}$)", fontsize=9)
    ax.set_title(title, fontsize=9.5, loc="left", pad=4)
    lines = [f"n = {len(y)}", f"raw $\\rho$ = {o['raw']:+.2f}",
             f"| distance  {o['pd_']:+.2f}"]
    if np.isfinite(o["pdd"]):
        lines.append(f"| distance, degree  {o['pdd']:+.2f}")
    if np.isfinite(o["pdr"]):
        lines.append(f"| distance, rSASA  {o['pdr']:+.2f}")
    # 散文の注記はキャプションにあるので図には入れない（版面と 8 pt の両立）
    ax.text(0.0, -0.34, "\n".join(lines), transform=ax.transAxes, fontsize=8,
            color="#55657a", va="top", linespacing=1.5)
    return dict(resnums=res_list, y=y, phi=o["phi"], source=list(src_res))


def write_maps(axis: dict) -> list[str]:
    """測定残基の順位を書き出し、PyMOL に 3 枚描かせる（図 6 の下段）。

    **単位の違う量を同じ色に載せない**ため、実験値 ΔΔΔG と計算値 φ はそれぞれ
    **測定された残基の中での順位**に直す（外部査読の但し書き）。食い違いは順位の差。
    """
    from scipy.stats import rankdata
    import subprocess

    re_ = rankdata(axis["y"])
    rm = rankdata(axis["phi"])
    js = ROOT / "figures/fig6A_ligand_axis.json"
    js.write_text(json.dumps({
        "source": axis["source"],
        "rank_exp": {str(r): float(v) for r, v in zip(axis["resnums"], re_)},
        "rank_model": {str(r): float(v) for r, v in zip(axis["resnums"], rm)},
        "rank_diff": {str(r): float(a - b) for r, a, b
                      in zip(axis["resnums"], rm, re_)},
    }, indent=1))
    worst = sorted(zip(axis["resnums"], rm - re_), key=lambda t: -abs(t[1]))[:3]
    print("    順位の食い違いが大きい残基: "
          + ", ".join(f"{r} ({d:+.0f})" for r, d in worst))
    subprocess.run(["pymol", "-cq", str(ROOT / "analysis/pymol/fig_experiment_maps.py")],
                   cwd=ROOT, check=True)
    return ["fig6A_map_exp.png", "fig6A_map_model.png", "fig6A_map_diff.png"], dict(worst)


def show_map(ax, name: str, title: str, note: str, label: dict | None = None):
    import matplotlib.image as mpimg
    img = mpimg.imread(ROOT / f"figures/{name}")
    ax.imshow(img, extent=[0.0, 1.0, 1.0, 0.0], interpolation="bilinear")
    ink = (img[:, :, :3].min(axis=2) < 0.96)
    ys, xs = np.nonzero(ink)
    pad = 0.015
    ax.set_xlim(xs.min() / img.shape[1] - pad, xs.max() / img.shape[1] + pad)
    ax.set_ylim(ys.max() / img.shape[0] + pad, ys.min() / img.shape[0] - pad)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontsize=9.5, loc="left", pad=3)
    if label:
        proj = json.loads((ROOT / "figures/fig1A_labels.json").read_text())["residues"]
        off = {338: (26, -14), 347: (-26, 10), 399: (24, 10)}
        for r, d in label.items():
            if str(r) not in proj:
                continue
            x, y = proj[str(r)]
            ax.annotate(f"{r} ({d:+.0f})", (x, y), xytext=off.get(r, (22, -10)),
                        textcoords="offset points", fontsize=8, color="#3b4a5c",
                        ha="left" if off.get(r, (22, 0))[0] > 0 else "right",
                        arrowprops=dict(arrowstyle="-", lw=0.45, color="#9aa6b4",
                                        shrinkA=0.5, shrinkB=2.5))
    ax.text(0.0, -0.02, note, transform=ax.transAxes, fontsize=8.06,
            color="#55657a", va="top", linespacing=1.5)


def main() -> int:
    print(__doc__)
    seq, rn = pdz3_sequence()
    idx = {r: i for i, r in enumerate(rn)}
    Ws = graphs(rn)

    fig = plt.figure(figsize=(7.42, 3.05))
    gs = fig.add_gridspec(1, 3, wspace=0.42,
                          left=0.085, right=0.985, top=0.90, bottom=0.26)
    axes = [fig.add_subplot(gs[0, k]) for k in range(3)]

    axis_alpha3(axes[0], Ws, rn, idx)
    axis_dmc(axes[1], "B  His372 source", load_chi(), [SOURCE],
             Ws, rn, idx, "the raw rank order does not\nsurvive distance")
    lig_src, _ = ligand_source(rn, P_MINUS_2)
    axis = axis_dmc(axes[2], "C  ligand source", load_laursen(),
                    lig_src, Ws, rn, idx, "here the covariates do not\nabsorb it")

    for ax in axes:
        ax.tick_params(labelsize=8.37)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    save(fig, "Fig7")

    # 同じ軸（C）を構造の上に。順位に直してから着色する。
    # 2026-11-24: 中心的な結論を直接支えないので S1 Appendix に移した（FigS4）。
    maps, worst = write_maps(axis)
    n_meas = len(axis["resnums"])
    fig2 = plt.figure(figsize=(7.42, 3.30))
    gs2 = fig2.add_gridspec(1, 3, wspace=0.42,
                            left=0.02, right=0.98, top=0.92, bottom=0.20)
    show_map(fig2.add_subplot(gs2[0, 0]), maps[0], "A  measured coupling",
             f"rank among the {n_meas}\nmeasured residues, low to high;\n"
             "source residues in grey")
    show_map(fig2.add_subplot(gs2[0, 1]), maps[1], "B  calculated potential",
             "same residues, same view,\nranked the same way")
    show_map(fig2.add_subplot(gs2[0, 2]), maps[2], "C  where they disagree",
             "rank of B minus rank of A;\nred where the calculation\nranks a residue too high",
             label=worst)
    save(fig2, "FigS3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
