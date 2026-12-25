"""α3 軸の言語モデルのグラフに B2a・B2b・B8 をかける（事後の追加、2026-12-25）。

**位置づけ ── 事前登録した判定ではない**

PDZ3 の凍結した本番は**結合面 → 一様シンク・導管スコア**で、そこでは
Jacobian・W^mask・attention・構造の 4 つすべてが同じ Lehner 46 残基に対して評価済み
（基準 A は合格ゼロ、基準 B は 6.0 Å の Jacobian のみ）。
一方 **α3 → 結合面という注入は 2026-11-08 に構造 W 専用の基準線として作られたまま**で、
言語モデルのグラフを入れていなかった（本文 `No language-model network enters that analysis.`）。
**この実行はその非対称を埋めるための事後の追加**であり、基準 A・B の関門も格子も緩めていない。

**測ること**

  (1) **符号** ── 共変量を統制したあとの偏相関。負なら当初の機構の予測を支持しない。
  (2) **B2a** ── 辺を保って重みだけシャッフル。非有意なら**重みの寄与は検出されない**
      （重みが無関係だという証明ではない）。
  (3) **B2b** ── 二重辺交換。次数・辺数・重みの多重集合を保ち**どのペアを結ぶかだけ**を乱す。
      **非連結になった引きは区別して数える**（「壊れたから消えた」と「測れなかった」を
      取り違えない。2026-11-23 に旧 B2b で起きた失敗）。
  (4) **B8** ── 配列隔たりだけの W。
  (5) **連結性** ── 連結成分、ソース・シンク・評価残基の所属。
  (6) **電流保存** ── ‖Lφ − b‖、ソースの正味電流 +1、シンクの正味電流 −1。

**乱数の規律（2026-12-25、外部指摘を受けて改めた）**

旧版は 1 本の Generator を順に消費していたため、**無関係な解析を足すと後続の引きが動いた**
（実際 `Y_1st` の B2a が B2b の追加で +0.005 ± 0.004 → +0.004 ± 0.003 に動いた。
`data/pdz3/energy/README.md` に記録した 12-13 の事故と同型）。
**対処 2 つ**:

  * **ストリームを (ナルモデルの種類, 接触閾値) ごとに分ける。**
    `default_rng([SEED, cut_key, null_id])` なので、解析の追加や実行順序では動かない。
  * **同じ条件では同一のランダム化グラフを全ての実験量・読み出しで使う** ──
    引きごとに φ と I_m を 1 度だけ作り、そこで `Y_C` と `Y_1st` の両方を評価する。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import pearsonr, rankdata, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from plmatd import eval as ev, graph as g, jacobian as jac, nulls  # noqa: E402
from pdz3_structure_diffusion import residue_atoms, PDB  # noqa: E402
from pilot_attention_artifact import seq_gap_profile_W  # noqa: E402
from pilot_paths_three_ways import (  # noqa: E402
    CFG, DEVICE, MODEL, STRUCT_MODE, match_density, pdz3_sequence, structure_W,
    structure_label,
)

XLSX = ROOT / "data/pdz3/hidalgo2026/Suppl_table_energies.xlsx"
ALPHA3 = list(range(394, 403))
R = int(os.environ.get("PLMATD_R", "200"))
SEED = 20261225
NULL_ID = {"B2a": 0, "B2b": 1}


def cut_key() -> int:
    """接触閾値から決まる整数。文字列ハッシュに依存させない。"""
    return 780 if STRUCT_MODE == "ca" else int(round(float(STRUCT_MODE[2:]) * 100))


def stream(null_name: str) -> np.random.Generator:
    return np.random.default_rng([SEED, cut_key(), NULL_ID[null_name]])


def partial_corr(s, y, ctrl) -> float:
    """共変量を統制したあとの偏相関。

    **定義を `controlled_regression` に合わせる（2026-12-25、外部指摘を受けて訂正）。**
    あちらは全変数をランク変換してから OLS を組むので、対応する偏相関は
    **ランク変換した残差どうしの Pearson** である。これなら

        F = (n − k − 2) · r² / (1 − r²)、  ΔR² = r² · (1 − R²_共変量)

    が厳密に成り立つ（n = 46, k = 4 で df2 = 40。格子 5 点すべてで照合済み）。
    旧版は**残差どうしの Spearman**（残差を再ランク）を返していたため、
    同じ式に入れると p が 0.02〜0.09 ずれた。数値の不整合ではなく定義の食い違い。
    """
    X = np.column_stack([np.ones(len(y))] + [rankdata(c) for c in ctrl])
    rs = rankdata(s) - X @ np.linalg.lstsq(X, rankdata(s), rcond=None)[0]
    ry = rankdata(y) - X @ np.linalg.lstsq(X, rankdata(y), rcond=None)[0]
    return float(pearsonr(rs, ry).statistic)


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
    dist_lig = np.array([np.linalg.norm(np.array(prot[r])[:, None, :] - lx[None, :, :],
                                        axis=-1).min() for r in rn])
    src = [r for r in ALPHA3 if r in idx]
    snk = [r for r in rn if dist_lig[idx[r]] < 5.0 and r not in src]
    si = [idx[r] for r in src]
    ks = [idx[r] for r in snk]
    pos = [p for p in cov.index if p in idx and p not in set(src) | set(snk)]
    ki = np.array([idx[p] for p in pos])
    terminals = list(si) + list(ks) + list(ki)

    seq, rn_seq = pdz3_sequence()
    assert rn_seq == rn
    with np.load(ROOT / "cache/J" / f"{MODEL}_pdz3_1be9A_{DEVICE}.npz",
                 allow_pickle=False) as z:
        assert str(z["sequence"]) == seq
        W_jac_raw = jac.jacobian_to_W(z["J"].astype(np.float32), CFG)
    W_str_raw = structure_W(rn)
    iu = np.triu_indices(n, k=1)
    n_edges = int((W_str_raw[iu] > 0).sum())
    W_jac = match_density(W_jac_raw, n_edges)
    W_str = match_density(W_str_raw, n_edges)

    print(f"構造 W = {structure_label()} / 辺 {n_edges} 本 / ソース α3 {len(src)}"
          f" → シンク 結合面 {len(snk)} / 評価 {len(pos)} 残基")
    print(f"R = {R} / seed = {SEED} / cut_key = {cut_key()}"
          f" / ストリーム = default_rng([seed, cut_key, null_id])")

    base = {
        "B0a α3距離": cov.loc[pos, "min_disAll_ChelixAll_byResidue"].to_numpy(float),
        "B0b リガンド距離": cov.loc[pos, "scHAmin_ligand"].to_numpy(float),
        "rSASA": cov.loc[pos, "rSASA_1be9"].to_numpy(float),
    }
    ys = {k: v.reindex(pos).to_numpy(float) for k, v in Ys.items()}
    okm = {}
    for yk, y in ys.items():
        m = np.isfinite(y)
        for v in base.values():
            m &= np.isfinite(v)
        okm[yk] = m

    def readouts(W):
        P = g.pinv_laplacian(g.laplacian(W))
        phi = g.potential(P, si, sink=ks)
        return {"φ": phi, "I_m": g.node_currents(g.edge_currents(W, phi))}, phi

    def dr2_all(W) -> dict[tuple[str, str], float]:
        """1 つのグラフから、全ての (実験量, 読み出し) の ΔR² を一度に出す。"""
        rd, _ = readouts(W)
        deg = W.sum(1)[ki]
        out = {}
        for yk, y in ys.items():
            m = okm[yk]
            cc = dict({k: v[m] for k, v in base.items()}, **{"B6 次数": deg[m]})
            for sname, sv in rd.items():
                out[(yk, sname)] = ev.controlled_regression(sv[ki][m], y[m], cc).delta_r2
        return out

    def connected(W) -> bool:
        _, comp = connected_components(csr_matrix((W > 0).astype(int)), directed=False)
        return len({comp[i] for i in terminals}) == 1

    # ---- (5) 連結性 / (6) 電流保存 ----
    print("\n--- (5) 連結性 / (6) 電流保存 ---")
    for lab, W in (("Jacobian", W_jac), ("構造", W_str)):
        ncomp, comp = connected_components(csr_matrix((W > 0).astype(int)),
                                           directed=False)
        c0 = comp[si[0]]
        bvec = np.zeros(n)
        bvec[si] = 1.0 / len(si)
        bvec[ks] = -1.0 / len(ks)
        _, phi = readouts(W)
        F = g.edge_currents(W, phi)
        print(f"  {lab:<10} 成分 {ncomp} / ソース同成分 {sum(comp[i] == c0 for i in si)}/{len(si)}"
              f" / シンク {sum(comp[i] == c0 for i in ks)}/{len(ks)}"
              f" / 評価 {sum(comp[i] == c0 for i in ki)}/{len(ki)}"
              f" / ‖Lφ−b‖ {np.linalg.norm(g.laplacian(W) @ phi - bvec):.2e}"
              f" / 正味 {F[si].sum():+.6f}, {F[ks].sum():+.6f}")

    # 張り替えを本物と同じ admissible 集合に限る（2026-11-23 の決定。
    # 限らないとナルモデルだけが配列隣接の辺を持てて位置と交絡する）
    gap = np.abs(np.subtract.outer(np.array(rn), np.array(rn)))
    allowed = gap > CFG.backbone_exclude
    print(f"\n張り替えの admissible 集合: |i−j| > {CFG.backbone_exclude}"
          f"（本物の Jacobian が持つ禁止辺 "
          f"{int((W_jac[np.triu_indices(n, 1)] > 0)[(gap[np.triu_indices(n, 1)] <= CFG.backbone_exclude)].sum())} 本）")

    # ---- 観測値 ----
    obs = {"Jacobian": dr2_all(W_jac), "構造": dr2_all(W_str)}
    print("\n--- 観測値（4 共変量を同時制御）---")
    print(f"  {'W':<10}{'量':<7}{'読み出し':<7}{'生ρ':>8}{'ΔR²':>9}{'p':>10}{'偏相関(ランクPearson)':>12}")
    for lab, W in (("Jacobian", W_jac), ("構造", W_str)):
        rd, _ = readouts(W)
        deg = W.sum(1)[ki]
        for yk, y in ys.items():
            m = okm[yk]
            cc = dict({k: v[m] for k, v in base.items()}, **{"B6 次数": deg[m]})
            for sname, sv in rd.items():
                ss, yy = sv[ki][m], y[m]
                r = ev.controlled_regression(ss, yy, cc)
                print(f"  {lab:<10}{yk:<7}{sname:<7}"
                      f"{spearmanr(ss, yy).statistic:>+8.3f}{r.delta_r2:>+9.3f}"
                      f"{r.p_value:>10.3g}{partial_corr(ss, yy, list(cc.values())):>+9.3f}")

    # ---- ナルモデル（同じグラフを全ての量・読み出しで使う）----
    print("\n--- ナルモデル（Jacobian のグラフを乱す。引きごとに次数を作り直す）---")
    draws: dict[str, list[dict]] = {}
    conn: dict[str, list[bool]] = {}
    swap_frac = []
    for nname in ("B2a", "B2b"):
        rng = stream(nname)
        dd, cc_ = [], []
        for _ in range(R):
            if nname == "B2a":
                Wn = nulls.shuffle_edge_weights(W_jac, rng)
            else:
                Wn, got = nulls.degree_preserving_rewire(
                    W_jac, rng, allowed=allowed)
                swap_frac.append(got)
            dd.append(dr2_all(Wn))
            cc_.append(connected(Wn))
        draws[nname] = dd
        conn[nname] = cc_
    W_b8 = match_density(seq_gap_profile_W(W_jac), n_edges)
    b8 = dr2_all(W_b8)

    print(f"  {'量':<7}{'読み出し':<7}{'観測':>8}"
          f"{'B2a 平均':>11}{'B2a p':>9}{'B2b 平均':>11}{'B2b p':>9}"
          f"{'B2b 連結のみ p':>15}{'B8':>8}")
    for yk in ys:
        for sname in ("φ", "I_m"):
            o = obs["Jacobian"][(yk, sname)]
            line = f"  {yk:<7}{sname:<7}{o:>+8.3f}"
            for nname in ("B2a", "B2b"):
                v = np.array([dd[(yk, sname)] for dd in draws[nname]])
                p = (1 + int((v >= o - 1e-12).sum())) / (1 + len(v))
                line += f"{v.mean():>+11.3f}{p:>9.3g}"
                if nname == "B2b":
                    msk = np.array(conn[nname])
                    vc = v[msk]
                    pc = (1 + int((vc >= o - 1e-12).sum())) / (1 + len(vc))
                    line += "  " + f"{f'{pc:.3g} (n={len(vc)})':>15}"
            line += f"{b8[(yk, sname)]:>+8.3f}"
            print(line)
    print(f"  B2b: 交換達成 {np.mean(swap_frac):.2f}"
          f" / 端子が連結 {int(np.sum(conn['B2b']))}/{R}"
          f"（B2a は辺を保つので {int(np.sum(conn['B2a']))}/{R}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
