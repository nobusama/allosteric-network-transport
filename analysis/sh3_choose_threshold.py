"""GRB2-SH3 で接触閾値を決めて凍結する（宣言した規則のまま）。

**規則（走らせる前に §5.27 で固定済み。ここでは実行するだけ）**

* 目的関数 = 構造 W の導管スコアが **GRB2-SH3 の結合 ΔΔG** に残す **ΔR²**
  （共変量は PDZ3 と同じ構成：ソース距離・保存度・ΔΔG_folding・次数・rSASA。
   評価はペプチド界面の 13 残基を除いた残基）
* 探索範囲 = 側鎖重原子 **4.5–7.0 Å、0.25 Å 刻み**
* 制約 = グラフが**連結**であること
* 決定 = 制約を満たす中で ΔR² 最大。**同点なら小さい方**（精度を優先）
* folding ΔΔG は副次として報告するが**選択には使わない**
* 決まった値を全解析に適用し直し、以後動かさない

**代償（§5.27 に明記）**：SH3 の実験データで選ぶので SH3 は以後「検定に使える系」ではなくなる。

**データ**：`data/sh3/`（Faure … Lehner, *Nature* 604, 175–183 (2022)）。
構造 2VWF chain A = 残基 1–56、chain B = 14 残基ペプチド。mochi の位置番号は 1–56 で一致。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from plmatd import esmc, eval as ev, graph as g  # noqa: E402
from plmatd.structure import contact_W_sidechain  # noqa: E402
from pilot_conduit_score import hubness_field  # noqa: E402

PDB = ROOT / "data/pdb/2vwf.pdb"
RSASA_PDB = ROOT / "data/sh3/2vwf_RSASA.pdb"
WEIGHTS = ROOT / "data/sh3/GRB2SH3_mochi_model_weights.txt"
MODEL, DEVICE = "esmc-300m", "mps"
LIG_CUT = 4.5
GRID = np.arange(4.5, 7.01, 0.25)

AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
       "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
       "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
       "TYR": "Y", "VAL": "V"}
BB = {"N", "CA", "C", "O", "OXT"}


def atoms(chain: str, sidechain: bool = True, pdb: Path = PDB):
    out: dict[int, list] = {}
    res: dict[int, str] = {}
    for ln in pdb.read_text().splitlines():
        if ln[:4] != "ATOM" or ln[21] != chain or ln[76:78].strip() == "H":
            continue
        nm, rt, r = ln[12:16].strip(), ln[17:20].strip(), int(ln[22:26])
        res[r] = rt
        if sidechain and nm in BB and not (rt == "GLY" and nm == "CA"):
            continue
        out.setdefault(r, []).append(
            [float(ln[30 + 8 * i:38 + 8 * i]) for i in range(3)])
    return {k: np.array(v) for k, v in out.items()}, res


def main() -> int:
    print(__doc__)
    print("=" * 92)

    A, res = atoms("A")
    rn = sorted(A)
    idx = {r: i for i, r in enumerate(rn)}
    n = len(rn)
    seq = "".join(AA3[res[r]] for r in rn)
    B, _ = atoms("B", sidechain=False)
    bx = np.vstack(list(B.values()))
    iface = [r for r in rn
             if np.linalg.norm(A[r][:, None] - bx[None], axis=-1).min() < LIG_CUT]
    si = [idx[r] for r in iface]
    keep = [i for i in range(n) if rn[i] not in set(iface)]
    pos = [rn[i] for i in keep]
    ki = np.array(keep)
    print(f"2VWF chain A {n} 残基 / 配列 {seq}")
    print(f"ペプチド界面（ソース）{len(iface)} 残基 = {iface}")
    print(f"評価 {len(pos)} 残基（界面を除く）\n")

    # ---- 実験値 ----
    d = pd.read_csv(WEIGHTS, sep="\t")
    m = d[d.id != "WT"].copy()
    m["p"] = m.id.str.extract(r"^[A-Z](\d+)[A-Z]$").astype(int)
    yb = m.groupby("p")["binding_coefficient"].apply(lambda x: np.abs(x).mean())
    yf = m.groupby("p")["folding_coefficient"].apply(lambda x: np.abs(x).mean())
    y_bind = yb.reindex(pos).to_numpy(float)
    ddg_fold = yf.reindex(pos).to_numpy(float)
    print(f"結合 ΔΔG（|平均|）中央 {np.nanmedian(y_bind):.3f} kcal/mol、"
          f"欠損 {int(np.isnan(y_bind).sum())}")
    print(f"折り畳み ΔΔG（|平均|）中央 {np.nanmedian(ddg_fold):.3f}、"
          f"欠損 {int(np.isnan(ddg_fold).sum())}")

    # ---- rSASA（著者が B 因子欄に入れたもの）----
    rs: dict[int, float] = {}
    for ln in RSASA_PDB.read_text().splitlines():
        if ln[:4] == "ATOM" and ln[21] == "A":
            rs.setdefault(int(ln[22:26]), float(ln[60:66]))
    rsasa = np.array([rs[r] for r in pos])

    # ---- 共変量（幾何と PLM）----
    C = np.array([A[r].mean(0) for r in rn])
    d_src = np.min(np.linalg.norm(C[:, None] - C[None, si], axis=-1), axis=1)[ki]
    backend = esmc.ESMCBackend(MODEL, device=DEVICE)
    lg = backend.logits([seq], batch_size=1)[0]
    pr = np.exp(lg - lg.max(axis=1, keepdims=True))
    pr /= pr.sum(axis=1, keepdims=True)
    entropy = (-(pr * np.log(pr + 1e-12)).sum(axis=1))[ki]

    ok_rows = np.isfinite(y_bind) & np.isfinite(ddg_fold)
    print(f"回帰に使える残基 {int(ok_rows.sum())} / 共変量 5 つ → df ≈ "
          f"{int(ok_rows.sum()) - 7}\n")

    print("=" * 92)
    print("### 閾値の走査（規則どおり：結合 ΔΔG の ΔR² を最大化、連結が制約）")
    print("=" * 92)
    print(f"{'閾値 Å':>8}{'辺':>6}{'成分':>6}{'連結':>6}"
          f"{'結合 ΔR²':>11}{'p(入れ子F)':>12}"
          f"{'折畳 ΔR²（副次）':>18}{'p':>10}")
    print("  " + "-" * 80)
    rows = []
    for cut in GRID:
        W = contact_W_sidechain({r: A[r] for r in rn}, rn, cutoff=float(cut), decay=None)
        ne = int((W[np.triu_indices(n, 1)] > 0).sum())
        ncomp, _ = connected_components(W > 0, directed=False)
        conn = ncomp == 1
        P = g.pinv_laplacian(g.laplacian(W))
        hub = hubness_field(W, P)
        I = g.node_currents(g.edge_currents(W, g.potential(P, si, sink=None)))
        cond = I / (I.sum() or 1) - hub / (hub.sum() or 1)
        ctl = {"B0": d_src[ok_rows], "B1": entropy[ok_rows],
               "B5": ddg_fold[ok_rows], "B6": W.sum(1)[ki][ok_rows],
               "B7": rsasa[ok_rows]}
        rb = ev.controlled_regression(cond[ki][ok_rows], y_bind[ok_rows], ctl)
        ctl2 = dict(ctl)
        ctl2.pop("B5")
        ctl2["B5b"] = y_bind[ok_rows]
        rf = ev.controlled_regression(cond[ki][ok_rows], ddg_fold[ok_rows], ctl2)
        rows.append((float(cut), ne, ncomp, conn, rb.delta_r2, rb.p_value,
                     rf.delta_r2, rf.p_value))
        print(f"{cut:>8.2f}{ne:>6}{ncomp:>6}{'○' if conn else '×':>5}"
              f"{rb.delta_r2:>+11.3f}{rb.p_value:>12.3g}"
              f"{rf.delta_r2:>+18.3f}{rf.p_value:>10.3g}")

    cand = [r for r in rows if r[3]]
    if not cand:
        print("\n連結になる閾値がありません。規則を見直す必要があります。")
        return 1
    best = max(r[4] for r in cand)
    chosen = min(r[0] for r in cand if abs(r[4] - best) < 1e-12)
    print()
    print("=" * 92)
    print(f"### 決定：側鎖重原子 {chosen:.2f} Å")
    print("=" * 92)
    print(f"  連結になる閾値 {min(r[0] for r in cand):.2f} Å 以上 / "
          f"結合 ΔR² の最大 {best:+.3f} / 同点は小さい方")
    sel = [r for r in rows if r[0] == chosen][0]
    print(f"  選ばれた閾値での辺 {sel[1]} 本、結合 ΔR² = {sel[4]:+.3f}（p = {sel[5]:.3g}）")
    print(f"  参考：これまで使ってきた 5.5 Å と 6.0 Å の結合 ΔR² は "
          + " / ".join(f"{r[0]:.1f} Å → {r[4]:+.3f}" for r in rows if r[0] in (5.5, 6.0)))
    print()
    print("【注意】n ≈ 43、共変量 5 つなので検定力は PDZ3 と同程度しかない。")
    print("選択は『規則どおりに決めた』ことが要点で、ΔR² の絶対値を主張するものではない。")
    print("この決定で SH3 は以後『検定に使える系』ではなくなる（§5.27 の代償）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
