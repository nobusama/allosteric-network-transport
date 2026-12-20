"""1 本目の図を全部描く（図 1・2・3a・3b・4・5・6。2026-11-21）。

解析はすべて済んでいる（§5.14・§5.18・§5.19・§5.31・§5.38）。この実行は
**同じ計算をやり直して図にするだけ**で、新しい主張は作らない。

**条件は §5.38 に揃える** ── 配列隣接の除外は凍結 config の **|i−j| ≤ 2**、
密度はその条件での**構造 W の辺数**。図 2 と同じ条件なので図どうしを並べて読める。
接触閾値は **6.0 Å**（感度格子の中央。格子の他の点は各解析のログにある）。

**ラベルは英語**（本文が英語なので図をそのまま使える）。出力は `figures/`。

| 図 | 中身 | もとの節 |
|---|---|---|
| 図 1  | ATD 2005 の実験とグラフの対応、到達時間の定義 | §8.3 |
| 図 2  | はしご 4 段（条件を揃えて。幅の出どころを記号で分ける） | §5.38 |
| 図 3a | ナルモデルが何を保存し何を壊すか ── 行列としての定義 | §5.18 |
| 図 3b | 重みを壊しても到達順序が動かない ── W × ナルモデルの帯 | §5.18 / §5.31 |
| 図 4  | 流れの分解 ── 経路は散り、ATD の公表経路は上位だが支配的でない | §5.14 |
| 図 5  | 劣化させた接触地図の分布の中での Jacobian の位置 | §5.19 |
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import itertools
import time
from pathlib import Path

import numpy as np
import matplotlib
from scipy.stats import spearmanr
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from plmatd import attention as attn_mod  # noqa: E402
from plmatd import energy as en, esmc, graph as g, jacobian as jac  # noqa: E402
from plmatd import mask as mask_mod, nulls  # noqa: E402
from plmatd.structure import contact_W_sidechain, sidechain_atoms  # noqa: E402
from pdz3_structure_diffusion import PDB  # noqa: E402
from pilot_attention_artifact import seq_gap_profile_W  # noqa: E402
from pilot_b2_arrival import random_topology, score  # noqa: E402
from pilot_ladder_matched import REPS, excl  # noqa: E402
from pilot_paths_three_ways import (  # noqa: E402
    CFG, DEVICE, MODEL, contains_subsequence, match_density, pdz3_sequence,
)
from pilot_flow_grid import CUTS as CUTS_GRID, decompose  # noqa: E402
from pilot_paths_three_ways import ATD_PATH, SOURCE, TARGET  # noqa: E402
from pilot_time_evolution import OFF_PATH  # noqa: E402

OUT = ROOT / "figures"
CUT = 6.0
EXCLUDE = 2
THRESH = 0.003
R = 200
SEED = 20261121

# n = 5・参照順位に同順位が 1 組あるときに Spearman が取り得る 30 通り。
# 3〜4 残基しか届かなかった引きを分布から外すために使う（値域は重ならない）。
ATTAINABLE_5 = frozenset(
    round(float(spearmanr([1, 1, 3, 4, 5], p).statistic), 6)
    for p in itertools.permutations(range(1, 6)))

# 色は単色系で統一（白黒印刷でも読める明度差をつける）
C_REAL, C_NULL, C_REF = "#2f4f6f", "#b9c6d4", "#b06a6a"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def save(fig, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=400)
    plt.close(fig)
    bb = fig.get_tightbbox(fig.canvas.get_renderer()) if False else None
    print(f"    → figures/{name}.pdf / .png")


# ----------------------------------------------------------------------------- 準備
def build() -> dict:
    seq, rn = pdz3_sequence()
    idx = {r: i for i, r in enumerate(rn)}
    n = len(rn)
    atoms, _ = sidechain_atoms(PDB, "A")
    A = {r: atoms[r] for r in rn}
    Wc = excl(contact_W_sidechain(A, rn, cutoff=CUT, decay=None), rn, EXCLUDE)
    n_edges = int((np.triu(Wc) > 0).sum())

    backend = esmc.ESMCBackend(MODEL, device=DEVICE)
    with np.load(ROOT / "cache/J" / f"{MODEL}_pdz3_1be9A_{DEVICE}.npz",
                 allow_pickle=False) as z:
        assert str(z["sequence"]) == seq
        Wj = jac.jacobian_to_W(z["J"].astype(np.float32), CFG)
    Wm = mask_mod.mask_to_W(backend, seq, CFG, batch_size=20)
    Wa = attn_mod.attention_to_W(backend.attention(seq), CFG)

    # 力場 W は一度だけ作って凍結する（2026-12-13、外部査読）。
    # pdbfixer の水素付加が非決定的なので、図を描き直すたびに数値が動いていた。
    # 図はここから読むだけにし、作り直すには下のファイルを明示的に退避する。
    frozen = ROOT / "data/pdz3/energy/energy_W_frozen.npz"
    FF_SPEC = "amber14/protein.ff14SB.xml; no cutoff; eps(r)=4r; |E_el+E_vdW|"
    pdb_sha = hashlib.sha256(Path(PDB).read_bytes()).hexdigest()[:16]
    if frozen.exists():
        with np.load(frozen, allow_pickle=False) as z:
            # 残基が同じでも座標・力場・除外条件が違えば別の行列なので全部照合する
            assert list(z["residues"]) == list(rn), "凍結した力場 W と残基が違う"
            assert str(z["pdb_sha256"]) == pdb_sha, "凍結した力場 W と入力構造が違う"
            assert int(z["backbone_exclude"]) == EXCLUDE, "除外条件が違う"
            assert str(z["forcefield"]) == FF_SPEC, "力場・誘電率の条件が違う"
            We = z["W"].astype(np.float64)
            w_sha = str(z["w_sha256"])
            assert hashlib.sha256(We.tobytes()).hexdigest()[:16] == w_sha, "W が壊れている"
        print(f"    力場 W は凍結したものを読む（{frozen.name}、W {w_sha}）")
    else:
        topo, pos, _ = en.prepare(Path(PDB), chain="A", ph=7.0)
        E_el, E_vd, _ = en.pair_energies(topo, pos, rn, eps_r=en.dielectric_4r)
        We = excl(np.abs(E_el + E_vd), rn, EXCLUDE)
        np.fill_diagonal(We, 0.0)
        np.savez_compressed(
            frozen, W=We, residues=np.asarray(rn), pdb_sha256=pdb_sha,
            backbone_exclude=EXCLUDE, forcefield=FF_SPEC,
            w_sha256=hashlib.sha256(We.tobytes()).hexdigest()[:16],
            frozen_on="2026-12-13", pdb=str(PDB), chain="A")
        print(f"    力場 W を新しく作って凍結した（{frozen.name}）")

    Ws = {
        "Energy W (force field)": We,
        "Contact W (structure)": Wc,
        "PLM Jacobian": Wj,
        r"PLM $W^{\mathrm{mask}}$": Wm,
        "PLM attention": Wa,
    }
    Ws_raw = dict(Ws)
    Ws = {k: match_density(v, n_edges) for k, v in Ws.items()}

    # 図 1 の配置に使う側鎖重心（2 次元に主成分で落とす。構造の図ではなくグラフの図）
    cen = np.array([np.asarray(atoms[r], dtype=float).mean(axis=0) for r in rn])
    Q = cen - cen.mean(axis=0)
    _, _, Vt = np.linalg.svd(Q, full_matrices=False)
    xy = Q @ Vt[:2].T

    return dict(seq=seq, rn=rn, idx=idx, n=n, Ws=Ws, Ws_raw=Ws_raw, n_edges=n_edges,
                si=idx[SOURCE], Wc=Wc, Wj_raw=Wj, A=A, xy=xy)


# ----------------------------------------------------------------------------- 図 1
def fig1(ctx: dict) -> None:
    """ATD 2005 の実験と、本研究が解くグラフの対応（2026-11-21）。

    **この図は新しい主張をしない。読み出しの定義を絵にするだけ。**
    A と B は**同じ配置の同じ残基**で、A が 2005 年に何を測ったか、B がその同じ
    タンパク質を本研究が何として扱うかを示す。C は**到達時間という量の定義**で、
    以後の全図（2・3b・6）がこの量で測られる。

    配置は側鎖重心の第 1・第 2 主成分（**構造の図ではなくグラフの図**なので、
    これは見やすさのための座標であって構造の主張ではない）。
    """
    print("### 図 1 ── ATD 2005 とグラフの対応、そして到達時間の定義")
    from plmatd import graph as gg

    rn, idx, si, n, xy = ctx["rn"], ctx["idx"], ctx["si"], ctx["n"], ctx["xy"]
    named = [327, 325, 341, 347, 353]          # ATD 2005 の公表順序
    rank = {327: 1, 325: 1, 341: 3, 347: 4, 353: 5}

    fig, axes = plt.subplots(1, 3, figsize=(7.50, 2.70))
    fig.subplots_adjust(wspace=0.42, bottom=0.18)

    # ラベルは注目する残基の重心から外向きに逃がす（重なりを避けるためだけの処理）
    key = named + [OFF_PATH, SOURCE]
    hub = xy[[idx[r] for r in key]].mean(axis=0)

    def away(r, d=11.0):
        v = xy[idx[r]] - hub
        nv = float(np.linalg.norm(v))
        u = v / nv if nv > 1e-9 else np.array([0.0, 1.0])
        return (float(u[0] * d), float(u[1] * d))

    # --- A: 2005 年が測ったもの（PyMOL で描いた 3 次元の図）---
    # 構造そのものは `analysis/pymol/fig1a_structure.py` が PyMOL で描き、
    # ラベルの位置（画像内の相対座標）を JSON で受け取る。文字は本文と同じ書体で
    # ここで打つ（PyMOL のラベルは重なりやすく、書体も揃わないため）。
    ax = axes[0]
    png = ROOT / "figures/fig1A_structure.png"
    js = ROOT / "figures/fig1A_labels.json"
    if not (png.exists() and js.exists()):
        raise FileNotFoundError(
            "図 1A の構造画像がない。先に `pymol -cq analysis/pymol/fig1a_structure.py`")
    import json as _json
    import matplotlib.image as mpimg
    im = mpimg.imread(png)
    ax.imshow(im, extent=[0.0, 1.0, 1.0, 0.0], interpolation="bilinear", zorder=0)
    # 白い余白を詰める（ラベルは同じ相対座標なのでそのまま使える）
    ink = (im[:, :, :3].min(axis=2) < 0.96)
    ys, xs = np.nonzero(ink)
    pad = 0.015
    x0, x1 = xs.min() / im.shape[1] - pad, xs.max() / im.shape[1] + pad
    y0, y1 = ys.min() / im.shape[0] - pad, ys.max() / im.shape[0] + pad
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)

    COL = {"source": "#a02020", "named": "#d9761a", "off": "#6b74c6"}
    # ラベルを逃がす向き（重なりを避けるためだけの手作業。構造の主張はない）
    OFFS = {372: (14, -20), 327: (-34, 0), 325: (24, 10), 341: (-34, -14),
            347: (10, 26), 353: (-14, 24), 392: (-10, 24), "ligand": (20, -26)}
    TXT = {372: "His372 heated", 327: "Ile327  (1)", 325: "Phe325  (1)",
           341: "Ile341  (3)", 347: "Ala347  (4)", 353: "Leu353  (5)",
           392: "Tyr392 off route", "ligand": "CRIPT"}
    for lab in _json.loads(js.read_text())["labels"]:
        key = lab["resi"] if lab["resi"] is not None else "ligand"
        col = COL.get(lab["kind"], "#55657a") if key != "ligand" else "#20808d"
        dx, dy = OFFS[key]
        ax.annotate(TXT[key], (lab["x"], lab["y"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=8.37, color=col,
                    ha="left" if dx > 0 else "right", va="center", zorder=5,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.4,
                                    shrinkA=0.5, shrinkB=1.5))
    ax.set_title("A  the 2005 simulation", fontsize=9.5, loc="left", pad=4)
    ax.text(0.0, -0.10, "numbers: published arrival order", transform=ax.transAxes,
            fontsize=8.5, color="#8a8a8a")

    # --- B: 本研究が解くもの ---
    # 配置は A と同じカメラの投影（`fig1a_structure.py` が全残基分を書き出す）。
    # A と B を同じ向きで並べて、どの残基がどこかを目で追えるようにするため。
    ax = axes[1]
    proj = _json.loads(js.read_text())["residues"]
    xyb = np.array([proj[str(r)] for r in rn], dtype=float)
    xyb[:, 1] *= -1.0          # 画像は上が負。matplotlib の向きに合わせる
    Wc = ctx["Ws"]["Contact W (structure)"]
    ii, jj = np.triu_indices(n, k=1)
    m = Wc[ii, jj] > 0
    for i, j in zip(ii[m], jj[m]):
        ax.plot(xyb[[i, j], 0], xyb[[i, j], 1], color="#c9d4e0", lw=0.3, zorder=1)
    ax.scatter(xyb[:, 0], xyb[:, 1], s=7, color="#8fa2b6", lw=0, zorder=2)

    # 加熱した残基と、経路外の対照。色は A と同じ
    ax.scatter(xyb[si, 0], xyb[si, 1], s=62, marker="*", color=COL["source"],
               lw=0, zorder=5)
    ax.annotate("372", (xyb[si, 0], xyb[si, 1]), xytext=(7, -7),
                textcoords="offset points", fontsize=8.06, color=COL["source"],
                ha="left", va="center", zorder=6)
    io = idx[OFF_PATH]
    ax.scatter(xyb[io, 0], xyb[io, 1], s=26, marker="D", facecolor="white",
               edgecolor=COL["off"], lw=0.9, zorder=4)
    ax.annotate(f"{OFF_PATH}", (xyb[io, 0], xyb[io, 1]), xytext=(7, -6),
                textcoords="offset points", fontsize=8.06, color=COL["off"],
                ha="left", va="center", zorder=6)

    # 途中の残基は丸で示し、番号は外へ逃がす（A と突き合わせられるように）。
    # この向きでは 341 と 353 が投影で重なるので、丸の中には入れない。
    hub = xyb[[idx[r] for r in named + [OFF_PATH, SOURCE]]].mean(axis=0)
    for r in named:
        i = idx[r]
        ax.scatter(xyb[i, 0], xyb[i, 1], s=30, facecolor="white",
                   edgecolor=COL["named"], lw=0.8, zorder=3)
        # 重なる 341 と 353 だけ向きを手で決め、残りは中心から外向きに逃がす
        manual = {353: (-16.0, 6.0), 341: (-4.0, -16.0), 347: (16.0, 6.0),
                  325: (16.0, -4.0)}
        if r in manual:
            off = manual[r]
        else:
            v = xyb[i] - hub
            nv = float(np.linalg.norm(v))
            u = v / nv if nv > 1e-9 else np.array([0.0, 1.0])
            off = (float(u[0] * 15), float(u[1] * 15))
        ax.annotate(f"{r}", (xyb[i, 0], xyb[i, 1]), fontsize=8,
                    xytext=off,
                    textcoords="offset points", color=COL["named"],
                    ha="center", va="center", zorder=4,
                    arrowprops=dict(arrowstyle="-", color=COL["named"], lw=0.35,
                                    shrinkA=0.5, shrinkB=2.0))
    ax.set_title(f"B  the graph ({int(m.sum())} edges)", fontsize=9.5, loc="left", pad=4)
    ax.text(0.0, -0.10, f"side-chain contact, {CUT} " + r"$\AA$"
            + "\nsame view as A", transform=ax.transAxes, fontsize=8.5,
            color="#8a8a8a", va="top", linespacing=1.5)

    for ax in axes[:2]:
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_aspect("equal")

    # --- C: 到達時間の定義 ---
    ax = axes[2]
    W = ctx["Ws"]["PLM Jacobian"]
    hk = gg.HeatKernel.from_laplacian(gg.laplacian(W))
    taus = np.logspace(-4.5, 1.3, 320)
    T0 = np.zeros(n); T0[si] = 1.0
    T = np.array([hk.evolve(t / hk.lambda2, T0) for t in taus])
    for i in range(n):
        ax.plot(taus, T[:, i], color="#e4eaf1", lw=0.4, zorder=1)
    got = []
    for r in named:
        i = idx[r]
        ax.plot(taus, T[:, i], color=C_REAL, lw=0.9, zorder=3)
        hit = np.where(T[:, i] >= THRESH)[0]
        if hit.size:
            ax.scatter([taus[hit[0]]], [THRESH], s=12, color=C_REAL, zorder=4, lw=0)
            got.append((r, taus[hit[0]]))
    i = idx[OFF_PATH]
    ax.plot(taus, T[:, i], color=C_REF, lw=0.9, ls="--", zorder=3)
    ax.axhline(THRESH, color="#8a8a8a", lw=0.5, ls=":", zorder=2)
    ax.text(taus[0] * 1.3, THRESH * 2.4, f"threshold {THRESH}", fontsize=8.5,
            color="#8a8a8a")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylim(1e-5, 1.3)
    ax.set_xlabel(r"dimensionless time $\lambda_2 t$")
    ax.set_ylabel(r"$[e^{-tL}]_{\mathrm{source},i}$", labelpad=1)
    ax.set_title("C  arrival time, defined", fontsize=9.5, loc="left", pad=4)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    print("    到達時間（PLM Jacobian、無次元）: "
          + "  ".join(f"{r} {t:.2e}" for r, t in got))
    rho = score(W, si, idx, THRESH)[0]
    print(f"    この順序と ATD 2005 の公表順序の Spearman = {rho:+.2f}")
    save(fig, "Fig1")


# ----------------------------------------------------------------------------- 図 2
def fig3(ctx: dict) -> None:
    """はしご ── 材料を 1 つずつ外しても ATD 2005 の順序との一致が落ちない（§5.38）。

    **条件は揃えてある**（除外 |i−j| ≤ 2、密度はその条件の構造 W の辺数）。
    **幅の出どころが 2 種類あるので記号で分ける** ──
      段 1（エネルギー W）の幅 = **水素の置き方の反復**（pdbfixer が走るたびに違う）
      段 2・3 の幅 = **接触閾値の感度格子**（5.50〜7.00 Å。密度の基準がそこで変わる）
    **n=5 なので隣接 1 つの入れ替えで ρ が 0.2 動く**（§5.38）。この分解能を図に書く。
    """
    print("### 図 2 ── はしご（4 段、条件を揃えて）")
    rn, idx, si, A = ctx["rn"], ctx["idx"], ctx["si"], ctx["A"]

    # 段 1 の幅は記録した 20 反復から読む（2026-12-13、外部査読）。
    # 水素の置き方が非決定的なので、走らせ直すと本文・表と別の引きになる。
    rung1_log = ROOT / "data/pdz3/ladder/rung1_orders.log"
    rung1_recorded = [float(m) for m in re.findall(r"rho=([+-][0-9.]+)", rung1_log.read_text())]
    assert len(rung1_recorded) == 20, len(rung1_recorded)
    print(f"    段 1 は記録した {len(rung1_recorded)} 反復を使う（{rung1_log.name}）")
    E_reps: list[np.ndarray] = []

    rungs = [("rung 1  force-field energy", "energy"),
             ("rung 2  structural contact", "Contact W (structure)"),
             ("rung 3  PLM Jacobian", "PLM Jacobian"),
             (r"           PLM $W^{\mathrm{mask}}$", r"PLM $W^{\mathrm{mask}}$"),
             ("           PLM attention", "PLM attention")]
    vals: dict[str, list[float]] = {lab: [] for lab, _ in rungs}
    for cut in CUTS_GRID:
        Wc = excl(contact_W_sidechain(A, rn, cutoff=cut, decay=None), rn, EXCLUDE)
        ne = int((np.triu(Wc) > 0).sum())
        for lab, key in rungs:
            if key == "energy":
                if cut != CUT:
                    continue
                vals[lab] += rung1_recorded
            elif key == "Contact W (structure)":
                vals[lab].append(score(match_density(Wc, ne), si, idx, THRESH)[0])
            else:
                vals[lab].append(
                    score(match_density(ctx["Ws_raw"][key], ne), si, idx, THRESH)[0])

    fig, ax = plt.subplots(figsize=(7.32, 3.75))
    for i, (lab, key) in enumerate(rungs):
        y = len(rungs) - 1 - i
        v = np.array([x for x in vals[lab] if np.isfinite(x)])
        src = "hydrogen placement" if key == "energy" else "contact threshold"
        mk = "o" if key == "energy" else "D"
        ax.axhline(y, color="#eef2f6", lw=6, zorder=0)
        if v.size > 1 and v.min() != v.max():
            ax.plot([v.min(), v.max()], [y, y], color="#8fa2b6", lw=1.4, zorder=2,
                    solid_capstyle="round")
        ax.scatter(v, np.full(v.size, y), s=20, marker=mk, color=C_REAL, zorder=3,
                   lw=0)
        rs = (f"{v.min():+.2f}" if v.min() == v.max()
              else f"{v.min():+.2f} to {v.max():+.2f}")
        ax.text(1.06, y, rs, fontsize=9.61, va="center", color="#33465c")
        print(f"    {lab:<34} {rs:>18}  (width: {src}, {v.size} points)")
    ax.axvspan(-1.1, 0.3, color="#faf0f0", zorder=-1)
    ax.text(-1.0, -0.52, "below +0.3: the ladder claim is weakened (declared)",
            fontsize=8.525, color=C_REF, va="center")
    ax.axhline(1.5, color="#cfd8e2", lw=0.6, ls=":", zorder=1)
    ax.text(1.06, 1.5, "for reference", fontsize=8.525, color="#8a8a8a", va="center")
    ax.axvline(0.6, color=C_REF, lw=0.6, ls="--", zorder=1)
    ax.text(0.6, len(rungs) - 0.34, "declared pass line +0.6", fontsize=8.525,
            color=C_REF, ha="center")
    ax.set_yticks(range(len(rungs)))
    ax.set_yticklabels([lab for lab, _ in reversed(rungs)], fontsize=9.5)
    ax.set_xlim(-1.1, 1.62); ax.set_ylim(-0.6, len(rungs) - 0.3)
    ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_xlabel("Spearman " + r"$\rho$" + " with the ATD 2005 arrival order\n"
                  r"($n=5$, tied reference; exact $=+0.97$, one swap $=+0.87$)")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    hs = [plt.Line2D([], [], marker="o", ls="", color=C_REAL, ms=4,
                     label=f"hydrogen placement ({len(rung1_recorded)})"),
          plt.Line2D([], [], marker="D", ls="", color=C_REAL, ms=4,
                     label=f"threshold grid ({CUTS_GRID[0]}-{CUTS_GRID[-1]} A)")]
    ax.legend(handles=hs, fontsize=8.99, loc="upper left", bbox_to_anchor=(-0.02, -0.3),
              frameon=False, handletextpad=0.3)
    save(fig, "Fig3")


# ----------------------------------------------------------------------------- 図 3a
def fig4(ctx: dict) -> None:
    """ナルモデルが何を保存し何を壊すかを、行列として定義する（§5.18・§5.31）。

    図 3b が帯（結果）を出すので、3a は**その帯が何の帯なのかを定義する**。
    同じ W（PLM Jacobian）から 4 つのナルモデルを作り、行列そのものと
    ATD 順序との ρ を並べる。**重みを壊しても落ちず、トポロジーを壊すと落ちる**
    ことが 1 行で見える。
    """
    print("### 図 3a ── ナルモデルの定義（行列として）")
    rng = np.random.default_rng(SEED)
    W = ctx["Ws"]["PLM Jacobian"]
    ne, si, idx = ctx["n_edges"], ctx["si"], ctx["idx"]
    # 乱数を含む 2 つ（B2a・B2c）は**1 回の引きの ρ を書かない**（2026-11-22）。
    # 分布の幅が n=5 の読み出しでは ±0.5 もあるので、1 枚の絵の下に 1 回の値を置くと
    # 帯（図 3b）と食い違って見える。行列は 1 回の引きを見せ、ρ は R 回の平均 ± SD。
    gap = np.abs(np.subtract.outer(np.asarray(ctx["rn"]), np.asarray(ctx["rn"])))
    allowed = gap > CFG.backbone_exclude
    stoch = {}
    for tag, fn in (("B2a", lambda r: nulls.shuffle_edge_weights(W, r)),
                    ("B2b", lambda r: nulls.degree_preserving_rewire(
                        W, r, allowed=allowed)[0]),
                    ("B2c", lambda r: random_topology(W, r))):
        # 本文の図 4・表 2 と同じ凍結した引きを使う（2026-12-14）。
        # 以前はここで引き直していたため、同じ seed・同じ R でも別の 200 回になり、
        # 本文（+0.84 / −0.05 / −0.03）と図（+0.82 / +0.01 / +0.03）が食い違っていた。
        # 併せて、参照 5 残基すべてに前線が届いた引きだけを使う（§Methods の規則）。
        frozen = json.loads(
            (ROOT / "data/pdz3/b2/fig4_stats.json").read_text())["rows"]["PLM Jacobian"]
        v = np.array([x for x in frozen[tag]["draws"]
                      if round(float(x), 6) in ATTAINABLE_5])
        stoch[tag] = (float(v.mean()), float(v.std()))
        _ = fn  # 行列の見本は下で 1 回引く
    panels = [
        ("observed", W, "edges and weights as inferred"),
        ("B2a", nulls.shuffle_edge_weights(W, rng), "weights shuffled, edges kept"),
        ("B2b", nulls.degree_preserving_rewire(W, rng, allowed=allowed)[0],
         "degree preserved, topology randomised"),
        ("B2c", random_topology(W, rng), "edge count kept, topology randomised"),
        ("B8", match_density(seq_gap_profile_W(W), ne), "sequence separation only"),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(7.50, 2.52))
    fig.subplots_adjust(wspace=0.22, top=0.72, bottom=0.14)

    def wrap(t: str) -> str:
        w = t.split()
        out, line = [], ""
        for x in w:
            if len(line) + len(x) + 1 > 14:
                out.append(line); line = x
            else:
                line = (line + " " + x).strip()
        out.append(line)
        return "\n".join(out)

    for ax, (tag, M, sub) in zip(axes, panels):
        V = np.array(M, dtype=float)
        pos = V[V > 0]
        vmax = np.quantile(pos, 0.98) if pos.size else 1.0
        ax.imshow(V, cmap="Blues", vmin=0, vmax=vmax, interpolation="nearest")
        if tag in stoch:
            mu, sd = stoch[tag]
            rho, rs = mu, f"{mu:+.2f} \\pm {sd:.2f}"
        else:
            rho = score(M, si, idx, THRESH)[0]
            rs = f"{rho:+.2f}" if np.isfinite(rho) else "source isolated\nby matching"
        ax.set_title(f"{tag}\n{wrap(sub)}", fontsize=8.2, loc="left", color="#33465c",
                     pad=3)
        ax.set_xlabel(rf"$\rho={rs}$" if np.isfinite(rho) else rs, fontsize=9.5,
                      color=C_REAL if tag == "observed" else "#55657a")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#c9d4e0"); sp.set_linewidth(0.5)
        print(f"    {tag:<10} {sub:<36} rho = {rs}")
    save(fig, "FigS2")


# ----------------------------------------------------------------------------- 図 3b
def fig5(ctx: dict) -> None:
    print("### 図 3b ── ナルモデルの帯（ρ with ATD 2005 arrival order）")
    rng = np.random.default_rng(SEED)
    stats_out: dict[str, dict] = {}   # 作図とは別に、引いた分布と統計量を記録に残す
    # 2026-12-14: 本文の図 4 も凍結した引きを読む。以前はここで引き直していたため、
    # 同じ seed でも図 S2 と別の 200 回になり、さらに 3〜4 残基しか届かなかった引きが
    # 混ざっていた。凍結 JSON（生の引き）は履歴として残し、上書きしない。
    frozen_rows = json.loads(
        (ROOT / "data/pdz3/b2/fig4_stats.json").read_text())["rows"]
    gap = np.abs(np.subtract.outer(np.asarray(ctx["rn"]), np.asarray(ctx["rn"])))
    allowed = gap > CFG.backbone_exclude
    rows = []
    for lab, W in ctx["Ws"].items():
        rho0 = score(W, ctx["si"], ctx["idx"], THRESH)[0]
        binary = len(np.unique(W[W > 0])) == 1
        dists: dict[str, np.ndarray] = {}
        fr = frozen_rows[lab]
        assert abs(float(fr["observed"]) - rho0) < 1e-9, (lab, fr["observed"], rho0)
        for key in ("B2a", "B2b", "B2c"):
            if key == "B2a" and binary:
                dists[key] = np.array([])     # 二値 W では恒等写像になる（§5.18）
                continue
            rec = fr.get(key)
            dists[key] = np.array([] if not rec else
                                  [float(x) for x in rec["draws"]
                                   if round(float(x), 6) in ATTAINABLE_5])
        pts = {
            "B8": score(match_density(seq_gap_profile_W(W), ctx["n_edges"]),
                        ctx["si"], ctx["idx"], THRESH)[0],
        }
        p2a = ((1 + int((dists["B2a"] >= rho0 - 1e-12).sum())) / (1 + len(dists["B2a"]))
               if dists["B2a"].size else np.nan)
        p2c = ((1 + int((dists["B2c"] >= rho0 - 1e-12).sum())) / (1 + len(dists["B2c"]))
               if dists["B2c"].size else np.nan)
        p2b = ((1 + int((dists["B2b"] >= rho0 - 1e-12).sum())) / (1 + len(dists["B2b"]))
               if dists["B2b"].size else np.nan)
        rows.append((lab, rho0, dists, pts, p2a, p2c))
        stats_out[lab] = {
            "observed": float(rho0),
            **{k: {"mean": float(v.mean()), "sd": float(v.std()), "n": int(v.size),
                   "draws": [float(x) for x in v]} if v.size else None
               for k, v in dists.items()},
            "p_B2a": None if np.isnan(p2a) else float(p2a),
            "p_B2b": None if np.isnan(p2b) else float(p2b),
            "p_B2c": None if np.isnan(p2c) else float(p2c),
        }
        d2a, d2b, d2c = dists["B2a"], dists["B2b"], dists["B2c"]
        s2a = ("degenerate (binary W)" if not d2a.size
               else f"{d2a.mean():+.2f}+-{d2a.std():.2f} p={p2a:.3f}")
        s2b = f"{d2b.mean():+.2f}+-{d2b.std():.2f} p={p2b:.3f}" if d2b.size else "—"
        s2c = f"{d2c.mean():+.2f}+-{d2c.std():.2f} p={p2c:.3f}" if d2c.size else "—"
        print(f"    {lab:<26} real {rho0:+.2f} | B2a {s2a} | B2b {s2b}"
              f" | B2c {s2c} | B8 {pts['B8']:+.2f}")

    fig, ax = plt.subplots(figsize=(5.56, 4.35))
    yk = {"B2a": 0.26, "B2b": 0.0, "B2c": -0.26}
    for i, (lab, rho0, dists, pts, p2a, p2c) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.axhline(y, color="#e8edf2", lw=6, zorder=0)
        for key, dy in yk.items():  # noqa: B007
            d = dists[key]
            if not d.size:
                ax.text(0.0, y + dy, "B2a degenerate (binary W)", fontsize=9.3,
                        color="#8a8a8a", va="center", ha="center")
                continue
            ax.scatter(d + rng.normal(0, 0.004, d.size), np.full(d.size, y + dy),
                       s=3, color=C_NULL, alpha=0.75, lw=0, zorder=1)
            ax.plot([d.mean()], [y + dy], marker="|", ms=7, color="#6b7c8c", zorder=2)
            ax.text(-1.30, y + dy, key, fontsize=9.3, color="#55657a",
                    va="center", ha="left")
        ax.scatter([pts["B8"]], [y], marker="^", s=16, facecolor="white",
                   edgecolor=C_REF, lw=0.8, zorder=3)
        # 観測値は 3 本のナルモデル全部に対する参照なので、群をまたぐ縦線で描く
        ax.plot([rho0, rho0], [y - 0.36, y + 0.36], color=C_REAL, lw=1.0, zorder=4)
        ax.scatter([rho0], [y + 0.36], marker="D", s=22, color=C_REAL, zorder=5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)])
    ax.set_xlim(-1.42, 1.12)
    ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.axvline(0, color="#cfd8e2", lw=0.6, zorder=0)
    ax.set_xlabel("Spearman " + r"$\rho$" + " with the ATD 2005 arrival order\n"
                  r"($n=5$, tied reference; exact $=+0.97$, one swap $=+0.87$)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    hs = [plt.Line2D([], [], marker="D", ls="", color=C_REAL, ms=5, label="observed"),
          plt.Line2D([], [], marker="o", ls="", color=C_NULL, ms=4,
                     label=f"null draws, R={R}"),

          plt.Line2D([], [], marker="^", ls="", mfc="white", mec=C_REF, ms=4,
                     label="B8 position only")]
    ax.legend(handles=hs, fontsize=8.99, loc="upper left", ncol=2,
              bbox_to_anchor=(-0.02, -0.26),
              frameon=False, handletextpad=0.3, columnspacing=1.0)
    out = ROOT / "data/pdz3/b2/fig4_stats_5res.json"
    out.write_text(json.dumps(
        {"generated": "2026-12-14", "source": "fig4_stats.json, draws restricted to"
         " those reaching all five reference residues",
         "seed": SEED, "R": R, "cutoff": CUT,
         "backbone_exclude": EXCLUDE, "threshold": THRESH,
         "energy_W": "data/pdz3/energy/energy_W_frozen.npz",
         "rows": stats_out}, indent=1))
    print(f"    → {out.relative_to(ROOT)}")
    save(fig, "Fig4")


# ----------------------------------------------------------------------------- 図 4
def fig5_routes(ctx: dict) -> None:
    print("### 図 4 ── 流れの分解（H372 → I341）")
    si, ti = ctx["idx"][SOURCE], ctx["idx"][TARGET]
    atoms, _ = sidechain_atoms(PDB, "A")
    A = {r: atoms[r] for r in ctx["rn"]}
    rn = ctx["rn"]

    # 感度格子の 5 点すべてを 1 枚に重ねる（§5.39 の判定どおり、頑健なものだけ見せる）
    data: dict[str, list] = {"Contact W (structure)": [], "PLM Jacobian": []}
    for cut in CUTS_GRID:
        Wc = excl(contact_W_sidechain(A, rn, cutoff=cut, decay=None), rn, EXCLUDE)
        ne = int((np.triu(Wc) > 0).sum())
        for lab, W in (("Contact W (structure)", Wc),
                       ("PLM Jacobian", excl(ctx["Wj_raw"], rn, EXCLUDE))):
            r = decompose(match_density(W, ne), si, ti, rn)
            if r is None:
                continue
            npth, frac, n50, rk, sh = r
            data[lab].append((cut, frac, n50, rk, sh))
            print(f"    {lab:<24} {cut:>5} Å | top {frac[0] * 100:5.2f}% | "
                  f"50% in {n50:>3} paths | ATD published path "
                  + (f"rank {rk} ({sh * 100:.2f}%)" if rk else "absent"))

    fig, axes = plt.subplots(1, 2, figsize=(7.50, 3.10), sharey=True)
    shades = ["#b9c6d4", "#8fa3b8", "#6b829c", "#4a6680", "#2f4f6f"]
    for ax, lab in zip(axes, data):
        for (cut, frac, n50, rk, sh), col in zip(data[lab], shades):
            x = np.arange(1, len(frac) + 1)
            ax.plot(x, np.cumsum(frac) * 100, color=col, lw=0.9, zorder=2,
                    label=f"{cut} Å")
            ax.scatter([n50], [50], s=9, color=col, zorder=3, lw=0)
            if rk:
                ax.scatter([rk], [np.cumsum(frac)[rk - 1] * 100], marker="v", s=16,
                           color=C_REF, zorder=4, lw=0)
        ax.axhline(50, color="#cfd8e2", lw=0.6, ls=":", zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(1, 220)
        ax.set_ylim(0, 103)
        ax.set_title(lab, fontsize=9.5, pad=3)
        ax.set_xlabel("path rank (log scale)")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    sv = data["Contact W (structure)"]
    n50_all = [d[2] for d in sv]
    tops = [d[1][0] for d in sv]
    axes[0].set_ylabel("cumulative share of the\n"
                       r"H372 $\rightarrow$ I341 flow (%)")
    axes[0].legend(fontsize=9.3, frameon=False, loc="lower right", title="contact threshold",
                   title_fontsize=9.3, handlelength=1.2)
    axes[0].text(1.15, 99,
                 "no single path carries a majority,\n"
                 f"at any of the five thresholds:\nlargest "
                 f"{min(tops) * 100:.0f}\u2013{max(tops) * 100:.0f}% of the flow, and\n"
                 f"50% of it needs {min(n50_all)}\u2013{max(n50_all)} paths",
                 fontsize=8.99, color="#55657a", va="top")
    rks = [d[3] for d in data["Contact W (structure)"] if d[3]]
    axes[1].text(1.15, 99,
                 "\u25bc ATD 2005 published path\n"
                 f"structure W: rank {min(rks)}\u2013{max(rks)},\n"
                 "depending on the threshold\n"
                 "Jacobian: absent at every one",
                 fontsize=8.99, color=C_REF, va="top")
    save(fig, "Fig5")


# ----------------------------------------------------------------------------- 図 5
def fig9() -> None:
    print("### 図 5 ── 劣化させた接触地図の分布（§5.19 をそのまま再実行）")
    import pilot_degraded_contacts as dg

    seq, rn = dg.pdz3_sequence()
    ctx, Wt, Wj, Wm, gap, n_edges = dg.build_context()  # 下で用意する薄い入口
    rng = np.random.default_rng(dg.SEED)
    keys = ("stock_median", "rho_ATD", "lehner_hits")
    true_r, jac_r = dg.readouts(Wt, ctx), dg.readouts(Wj, ctx)
    dist = {k: [] for k in keys}
    for _ in range(dg.R):
        out = dg.readouts(dg.degrade(Wt, Wj, gap, rng), ctx)
        for k in keys:
            dist[k].append(out[k])
    for k in keys:
        d = np.array(dist[k], float)
        lo, hi = np.percentile(d, [5, 95])
        inside = lo <= jac_r[k] <= hi
        print(f"    {k:<14} true {true_r[k]:+.3f} | degraded {d.mean():.2f}±{d.std():.2f}"
              f" [5–95% {lo:.2f}–{hi:.2f}] | Jacobian {jac_r[k]:+.3f}"
              f" → {'inside' if inside else 'OUTSIDE'}")

    d = np.array(dist["stock_median"], float)
    lo, hi = np.percentile(d, [5, 95])
    fig, ax = plt.subplots(figsize=(7.36, 3.68))
    ax.axvspan(lo, hi, color="#eef2f6", zorder=0)
    ax.hist(d, bins=np.arange(d.min() - 2, d.max() + 4, 3), color=C_NULL,
            edgecolor="white", lw=0.5, zorder=1)
    ymax = ax.get_ylim()[1] * 1.28
    for x, col, name, dy in ((true_r["stock_median"], C_REF, "true contact map", 0.99),
                             (jac_r["stock_median"], C_REAL, "PLM Jacobian", 0.86)):
        ax.plot([x, x], [0, ymax * (dy - 0.06)], color=col, lw=1.2, zorder=3)
        ax.text(x + 0.7, ymax * dy, name, fontsize=10.075, color=col, va="top")
    ax.text(hi + 0.7, ymax * 0.60,
            f"5\u201395% of the degraded maps\n({lo:.0f}\u2013{hi:.0f}); "
            f"the Jacobian falls inside", fontsize=8.99, color="#55657a", va="top")
    ax.set_xlabel("median rank of Stock's 9 cluster-2 residues  (lower is better)")
    ax.set_ylabel("count")
    ax.set_ylim(0, ymax)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title("true contact map degraded to the Jacobian's own confusion matrix "
                 f"(R={dg.R})", fontsize=10.85, pad=4)
    save(fig, "Fig9")


# ----------------------------------------------------------------------------- 図 6
def fig2(ctx: dict) -> None:
    """方式の実証 ── 平衡の経路と、そこに至る時間経過を 1 つの L から出す（2026-11-21、user）。

    **user の言葉**: 「**平衡に達した時の経路と、そこに至るまでの時間経過を見れるようにしたことが
    新手法の特徴**」。図 2〜5 は L⁺ 側（平衡）か読み出しの検証で、**過渡そのものを見せる図がない**。
    1 ホップの attention 法には時間がないので、ここは差別化点そのものである。

    **示すこと（宣言）**
      A: **過渡** ── T_i(λ₂t) の全残基の曲線。ATD 2005 の 5 残基と経路外 Y392 を強調
      B: **前線は 3 次元空間を外向きに進む** ── 到達時間 対 ソースからの 3D 距離。
         **配列 1 本しか見ていない Jacobian でも空間的に整合した前線になる**のが要点。
         対照は位置だけのナルモデル（B8）と attention
      C: **過渡と平衡は同じ L から出るが同じものではない** ── 到達時間 対 平衡の電位 φ。
         相関するが散る＝**どちらか一方では足りない**（1 ホップ法は t → 0 の 1 点しか見ていない）

    **主張しないこと** ── 実時間（無次元時間 λ₂t しかない）。
    劣拡散の指数 α はナルモデルも同じ値を出すので W を区別せず、ここには載せない（§5.15）。
    """
    print("### 図 6 ── 言語モデルのグラフの上で時間発展を解く")
    from plmatd import graph as gg
    from pilot_attention_artifact import seq_gap_profile_W
    from plmatd.structure import sidechain_atoms as _sa

    rn, idx, si = ctx["rn"], ctx["idx"], ctx["si"]
    n = ctx["n"]
    at, _ = _sa(PDB, "A")
    X = {r: np.asarray(at[r], dtype=float) for r in rn}
    d3 = np.array([float(np.linalg.norm(X[SOURCE][:, None] - X[r][None], axis=-1).min())
                   for r in rn])

    named = [327, 325, 341, 347, 353]
    # Methods が述べる格子に統一（2026-12-13、外部査読）。図 1C の描画用格子とは別。
    taus = np.logspace(-4, 2, 4000)

    def series(W):
        hk = gg.HeatKernel.from_laplacian(gg.laplacian(W))
        lam2 = hk.lambda2
        T0 = np.zeros(n); T0[si] = 1.0
        return np.array([hk.evolve(t / lam2, T0) for t in taus])   # (len(taus), n)

    WJ = ctx["Ws"]["PLM Jacobian"]
    Ts = series(WJ)
    arr = {k: np.full(n, np.nan) for k in ("PLM Jacobian", "PLM attention", "B8 (position only)")}
    for k, W in (("PLM Jacobian", WJ),
                 ("PLM attention", ctx["Ws"]["PLM attention"]),
                 ("B8 (position only)",
                  match_density(seq_gap_profile_W(WJ), ctx["n_edges"]))):
        T = series(W)
        for i in range(n):
            hit = np.where(T[:, i] >= THRESH)[0]
            if hit.size:
                arr[k][i] = taus[hit[0]]
    # ソースは伝播先ではないので全グラフで除外する（2026-12-13、外部査読）。
    # 共通集合（Jacobian の到達）での値は analysis/check_fig2_matched_set.py が出す。
    matched = np.isfinite(arr["PLM Jacobian"]); matched[si] = False
    for k in arr:
        ok = np.isfinite(arr[k]); ok[si] = False
        r = spearmanr(d3[ok], arr[k][ok]).statistic
        rm = spearmanr(d3[matched], arr[k][matched]).statistic
        print(f"    {k:<22} 到達 {int(ok.sum())}/{n - 1} 残基 | "
              f"ρ(到達時間, 3D 距離) = {r:+.3f} | 共通 94 残基では {rm:+.3f}")

    # --- A: 3 次元の構造の上で前線が進む様子（PyMOL が描いた 4 枚）---
    # 素材: analysis/fields_for_pymol.py → analysis/pymol/fig_fields.py
    import json as _json
    import matplotlib.image as mpimg
    from matplotlib.colors import LinearSegmentedColormap

    fields = ROOT / "figures/fields.json"
    if not fields.exists():
        raise FileNotFoundError(
            "figures/fields.json がない。先に `python analysis/fields_for_pymol.py` と "
            "`pymol -cq analysis/pymol/fig_fields.py`")
    fdat = _json.loads(fields.read_text())

    fig = plt.figure(figsize=(7.50, 4.56))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.15], hspace=0.56, wspace=0.55,
                          left=0.08, right=0.98, top=0.93, bottom=0.11)
    # PyMOL の grey80_yellow_orange_red に合わせた色見本（カラーバー用）
    cmap = LinearSegmentedColormap.from_list(
        "heat", ["#cccccc", "#ffff00", "#ffa500", "#ff0000"])
    for k, lt in enumerate(fdat["times"]):
        axk = fig.add_subplot(gs[0, k])
        img = mpimg.imread(ROOT / f"figures/fig2A_heat_{k}.png")
        axk.imshow(img, interpolation="bilinear")
        ink = (img[:, :, :3].min(axis=2) < 0.96)
        ys, xs = np.nonzero(ink)
        axk.set_xlim(xs.min() - 12, xs.max() + 12)
        axk.set_ylim(ys.max() + 12, ys.min() - 12)
        axk.set_xticks([]); axk.set_yticks([])
        for sp in axk.spines.values():
            sp.set_visible(False)
        # ソースは伝播先ではないので除く（2026-12-13 に全読み出しで統一）
        reached = sum(1 for r, v in fdat["heat"][f"{lt:g}"].items()
                      if v >= THRESH and int(r) != SOURCE)
        axk.set_title(rf"$\lambda_2 t = {lt:g}$", fontsize=9.92, pad=2)
        axk.text(0.5, -0.04, f"{reached}/{n - 1} reached", fontsize=8.06, color="#8a8a8a",
                 ha="center", va="top", transform=axk.transAxes)
        if k == 0:
            axk.text(-0.04, 1.14, "A  the front on the structure", fontsize=9.5,
                     ha="left", va="bottom", transform=axk.transAxes)
    cax = fig.add_axes([0.37, 0.575, 0.26, 0.013])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap), cax=cax,
                      orientation="horizontal")
    cb.set_ticks([0.0, 1.0])
    cb.set_ticklabels([r"$10^{-4}$", r"$1$"])
    cb.ax.tick_params(labelsize=8, length=1.5, pad=1)
    cb.set_label(r"$T_i$, unit pulse on His372", fontsize=8, labelpad=1)
    cb.outline.set_visible(False)

    axes = [None, fig.add_subplot(gs[1, :2]), fig.add_subplot(gs[1, 2:])]
    ax = axes[1]
    styles = {"PLM Jacobian": (C_REAL, "o", 7),
              "PLM attention": ("#c99", "^", 6),
              "B8 (position only)": ("#b0bcc8", "s", 5)}
    for k, (col, mk, sz) in styles.items():
        ok = np.isfinite(arr[k]); ok[si] = False
        ax.scatter(d3[ok], arr[k][ok], s=sz, color=col, marker=mk, lw=0, alpha=0.75,
                   label=f"{k}  "
                         f"$\\rho$={spearmanr(d3[ok], arr[k][ok]).statistic:+.2f}")
    ax.set_yscale("log")
    ax.set_xlabel(r"side-chain distance from H372 ($\mathrm{\AA}$)")
    ax.set_ylabel(r"arrival time $\lambda_2 t$")
    ax.set_title("B  ordered in space", fontsize=9.5, pad=3, loc="left")
    ax.legend(fontsize=8.68, frameon=False, loc="lower right", handletextpad=0.2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    # --- C: 過渡 対 平衡（同じ L から出るが同じではない）---
    P = gg.pinv_laplacian(gg.laplacian(WJ))
    phi = gg.potential(P, si, sink=None)          # 一様シンク（平衡の近さ）
    ok = np.isfinite(arr["PLM Jacobian"]) & (np.arange(n) != si)
    rho_c = spearmanr(phi[ok], arr["PLM Jacobian"][ok]).statistic
    print(f"    過渡 対 平衡: ρ(到達時間, φ) = {rho_c:+.3f}（n={int(ok.sum())}）")
    ax = axes[2]
    ax.scatter(phi[ok], arr["PLM Jacobian"][ok], s=7, color=C_REAL, lw=0, alpha=0.7)
    for r in named + [392]:
        if not np.isfinite(arr["PLM Jacobian"][idx[r]]):
            continue
        col = C_REF if r == 392 else "#b06a00"
        ax.scatter([phi[idx[r]]], [arr["PLM Jacobian"][idx[r]]], s=18, lw=0.8,
                   facecolor="none", edgecolor=col, zorder=3)
        ax.annotate(str(r), (phi[idx[r]], arr["PLM Jacobian"][idx[r]]),
                    textcoords="offset points", xytext=(3, 2), fontsize=8.06, color=col)
    ax.set_yscale("log")
    ax.set_xlabel(r"steady-state potential $\varphi = L^{+}b$")
    ax.set_ylabel(r"arrival time $\lambda_2 t$")
    ax.set_title("C  transient vs steady state", fontsize=9.5, pad=3, loc="left")
    ax.text(0.03, 0.06,
            f"$\\rho$ = {rho_c:+.2f}: strong rank correlation\n"
            "between the arrival order and\n"
            "the steady-state potential",
            fontsize=8.4, color="#55657a", transform=ax.transAxes)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    save(fig, "Fig2")


def fig6_structure(ctx: dict) -> None:
    """定常の場を構造の上に置く ── 電流の地図と、その上に重なる経路（2026-11-22、user の指示）。

    user の言葉: 「**Steady State の経路も図を作りたい**」。
    §5.39 の棒グラフ（図 6）は占有率という**数**を出すが、**どこを通っているか**は見えない。
    ここは同じ分解を構造の上に置き直す。

    **示すこと**
      A: ノード電流 I_m の地図。ソース H372 からシンク I341 への 2 端子注入（図 6 と同じ境界条件）
      B: 太い順に 5 本の経路。線の太さは占有率。**5 本で全体の 1/3 ほどにしかならない**ことと、
         それらが**別々の道ではなく同じ領域の中で重なっている**ことが同時に見える

    **主張しないこと** ── 経路分解は一意ではない（S1 付録）。占有率は抽出手続きとともに読む。
    """
    print("### 図 7 ── 定常の電流と経路を構造の上に置く")
    import json as _json
    import matplotlib.image as mpimg
    from matplotlib.colors import LinearSegmentedColormap

    fdat = _json.loads((ROOT / "figures/fields.json").read_text())
    proj = _json.loads((ROOT / "figures/fig1A_labels.json").read_text())["residues"]
    src, tgt = fdat["source"], fdat["target"]

    fig, axes = plt.subplots(1, 2, figsize=(7.50, 3.32))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.08, wspace=0.06)

    def show(ax, name):
        img = mpimg.imread(ROOT / f"figures/{name}")
        ax.imshow(img, extent=[0.0, 1.0, 1.0, 0.0], interpolation="bilinear", zorder=0)
        ink = (img[:, :, :3].min(axis=2) < 0.96)
        ys, xs = np.nonzero(ink)
        pad = 0.015
        ax.set_xlim(xs.min() / img.shape[1] - pad, xs.max() / img.shape[1] + pad)
        ax.set_ylim(ys.max() / img.shape[0] + pad, ys.min() / img.shape[0] - pad)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)

    def mark(ax, resi, label, col, dx=9, dy=-8, marker="*", size=55):
        """注目する残基に印と文字を置く（dx<0 なら左側に逃がす）。"""
        x, y = proj[str(resi)]
        ax.scatter([x], [y], s=size, marker=marker, color=col, lw=0, zorder=5)
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8.37, color=col, ha="left" if dx > 0 else "right",
                    va="center", zorder=6)

    # --- A: 電流の地図 ---
    ax = axes[0]
    show(ax, "fig8A_current.png")
    mark(ax, src, "His372  source", "#7a1f6a")
    mark(ax, tgt, "Ile341  sink", "#1f5fa0", marker="s", size=26, dx=10, dy=12)
    ax.set_title("A  current through each residue", fontsize=9.5, loc="left", pad=4)
    cmap = LinearSegmentedColormap.from_list("cur", ["#cccccc", "#ffff00", "#ff0000"])
    cax = fig.add_axes([0.075, 0.115, 0.17, 0.016])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap), cax=cax,
                      orientation="horizontal")
    cb.set_ticks([0.0, 1.0]); cb.set_ticklabels(["0", "max"])
    cb.ax.tick_params(labelsize=8, length=1.5, pad=1)
    cb.set_label(r"node current $I_m$", fontsize=8.06, labelpad=1)
    cb.outline.set_visible(False)

    # --- B: 太い順に 5 本の経路 ---
    ax = axes[1]
    show(ax, "fig8A_plain.png")
    routes = fdat["routes"]
    cols = ["#b2182b", "#d6604d", "#ef8a62", "#f4a582", "#fddbc7"]
    for (rt, col) in zip(routes, cols):
        xy = np.array([proj[str(r)] for r in rt["nodes"]], dtype=float)
        ax.plot(xy[:, 0], xy[:, 1], color=col, lw=0.6 + 26.0 * rt["share"],
                solid_capstyle="round", alpha=0.95, zorder=3)
        ax.scatter(xy[1:-1, 0], xy[1:-1, 1], s=9, color=col, lw=0, zorder=4)
    mark(ax, src, "His372", "#a02020")
    mark(ax, tgt, "Ile341", "#1f5fa0", marker="s", size=26, dy=10)
    ax.set_title("B  the five widest routes", fontsize=9.5, loc="left", pad=4)
    txt = "\n".join(
        f"{rt['share'] * 100:4.1f}%  " + "–".join(str(x) for x in rt["nodes"][1:-1])
        for rt in routes)
    ax.text(0.02, 0.02, txt + f"\n\n{len(routes)} of {fdat['n_routes']} routes, "
            f"{sum(r['share'] for r in routes) * 100:.0f}% of the flow",
            transform=ax.transAxes, fontsize=8, color="#55657a", va="bottom",
            linespacing=1.5)
    print(f"    経路 {fdat['n_routes']} 本、最大 {routes[0]['share'] * 100:.2f}%、"
          f"上位 5 本で {sum(r['share'] for r in routes) * 100:.1f}%")
    save(fig, "Fig6")


def main() -> int:
    print(__doc__)
    print("=" * 96)
    t0 = time.time()
    ctx = build()
    print(f"PDZ3 {ctx['n']} 残基 / 側鎖 {CUT} Å / 除外 |i−j| ≤ {EXCLUDE}"
          f" / 密度 {ctx['n_edges']} 本 / config {CFG.hash()}\n")
    import os as _os
    only = {x for x in _os.environ.get("PLMATD_FIGS", "").split(",") if x}
    for name, fn in (("1", lambda: fig1(ctx)), ("2", lambda: fig2(ctx)),
                     ("3", lambda: fig3(ctx)), ("3a", lambda: fig4(ctx)),
                     ("3b", lambda: fig5(ctx)), ("7", lambda: fig5_routes(ctx)),
                     ("8", lambda: fig6_structure(ctx))):
        if not only or name in only:
            fn()
    # 原稿の Fig 7（実験との照合）は `analysis/figure_experiments.py` が作る。
    # fig9（劣化接触）は本文から外したので既定では作らない: PLMATD_FIGS=9 で呼べる。
    if "9" in only:
        fig9()
    print(f"\n所要 {time.time() - t0:.0f} 秒")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

