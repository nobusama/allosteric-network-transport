"""α3 → 結合面の軸に、言語モデルのグラフを足して同じ回帰にかける（2026-12-25、事後の追加）。

**位置づけ ── 事前登録した判定ではない**

PDZ3 の凍結した本番は**結合面 → 一様シンク・導管スコア**で、そこでは
Jacobian・W^mask・attention・構造の 4 つすべてが同じ Lehner 46 残基に対して評価済み
（基準 A は合格ゼロ、基準 B は 6.0 Å の Jacobian のみ）。
一方 **α3 → 結合面という注入は、2026-11-08 に構造 W 専用の基準線として作られたまま**で、
言語モデルのグラフを入れていない（`pdz3_alpha3_controlled.py` の docstring のとおり）。
本文もそう明示している（`No language-model network enters that analysis.`）。

**この実行は、その非対称を埋めるためだけの事後の追加**であり、
基準 A・B の関門も格子も緩めていない。
**事前登録した判定とは別に報告する。**

**測ること** ── `pdz3_alpha3_controlled.py` と同じ実験データ・同じソースとシンク・
同じ評価残基・同じ 4 共変量で、ネットワークを 4 通りに替えて φ と I_m の ΔR² を出す。
密度は常に構造 W の辺数に揃える。閾値は `PLMATD_STRUCT` で振る。

**結果の読み方（走らせる前に書く）**

n = 46 では **ΔR² が 0.05〜0.08 ないと検出力 80% に届かない**（2026-12-14 の訂正値）。
構造 W ですら +0.000〜+0.026 なので、**非検出はほぼ確実に出る**。
したがってこの比較は**「共変量を超える情報を持たないスコア」と「寄与が小さすぎて
この標本数では解像できないスコア」とを区別しない**。
**検出力を否定的結果の弁護に使わない**（2026-12-14 の規律）。得られるのは表の対称性である。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from plmatd import attention as attn_mod  # noqa: E402
from plmatd import esmc, eval as ev, graph as g, jacobian as jac, mask as mask_mod  # noqa: E402
from pdz3_structure_diffusion import residue_atoms, PDB  # noqa: E402
from pilot_paths_three_ways import (  # noqa: E402
    CFG, DEVICE, MODEL, match_density, pdz3_sequence, structure_W, structure_label,
)

XLSX = ROOT / "data/pdz3/hidalgo2026/Suppl_table_energies.xlsx"
ALPHA3 = list(range(394, 403))


def main() -> int:
    d = pd.read_excel(XLSX)
    b = d[d.assay == "Binding"]
    cov = b.groupby("Pos")[["min_disAll_ChelixAll_byResidue", "scHAmin_ligand",
                            "rSASA_1be9"]].first()
    Y = {}
    for key, term in (("Y_C (dddg_delC)", "dddg_delC"),
                      ("Y_1st (ddg_NpdzC)", "ddg_NpdzC")):
        sub = b[b.energy_term == term]
        if len(sub):
            Y[key] = sub.groupby("Pos")["total_mean_kcal_mol"].apply(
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
    ends = set(src) | set(snk)
    pos = [p for p in cov.index if p in idx and p not in ends]
    ki = np.array([idx[p] for p in pos])

    print(f"構造 W = {structure_label()} / ソース α3 {len(src)} 残基"
          f" → シンク 結合面 {len(snk)} 残基 / 評価 {len(pos)} 残基")

    seq, rn_seq = pdz3_sequence()
    assert rn_seq == rn, "PDB の残基番号と配列の残基番号が一致しない"
    Ws: dict[str, np.ndarray] = {}
    with np.load(ROOT / "cache/J" / f"{MODEL}_pdz3_1be9A_{DEVICE}.npz",
                 allow_pickle=False) as z:
        assert str(z["sequence"]) == seq
        Ws["Jacobian"] = jac.jacobian_to_W(z["J"].astype(np.float32), CFG)
    backend = esmc.ESMCBackend(MODEL, device=DEVICE)
    Ws["W^mask"] = mask_mod.mask_to_W(backend, seq, CFG, batch_size=20)
    Ws["attention"] = attn_mod.attention_to_W(backend.attention(seq), CFG)
    Ws["構造(参照)"] = structure_W(rn)

    iu = np.triu_indices(n, k=1)
    n_edges = int((Ws["構造(参照)"][iu] > 0).sum())
    print(f"密度は構造 W の辺数 {n_edges} 本に揃える\n")
    for k in list(Ws):
        Ws[k] = match_density(Ws[k], n_edges)

    base = {
        "B0a α3距離": cov.loc[pos, "min_disAll_ChelixAll_byResidue"].to_numpy(float),
        "B0b リガンド距離": cov.loc[pos, "scHAmin_ligand"].to_numpy(float),
        "rSASA": cov.loc[pos, "rSASA_1be9"].to_numpy(float),
    }

    for yname, yser in Y.items():
        y = yser.reindex(pos).to_numpy(float)
        print("=" * 86)
        print(f"### 結果変数 {yname}")
        print("=" * 86)
        print(f"{'ネットワーク':<14}{'読み出し':<8}{'生の ρ':>9}{'R²(共変量)':>11}"
              f"{'ΔR²':>9}{'F':>8}{'p':>10}{'n':>5}")
        print("-" * 86)
        for wlab, W in Ws.items():
            P = g.pinv_laplacian(g.laplacian(W))
            phi = g.potential(P, [idx[r] for r in src], sink=[idx[r] for r in snk])
            I = g.node_currents(g.edge_currents(W, phi))
            # B6 次数は「試す W 自身の重み付き次数」にする
            ctrl = dict(base, **{"B6 次数": W.sum(1)[ki]})
            ok = np.isfinite(y)
            for v in ctrl.values():
                ok &= np.isfinite(v)
            yy = y[ok]
            cc = {k: v[ok] for k, v in ctrl.items()}
            for sname, s in (("φ", phi[ki]), ("I_m", I[ki])):
                ss = s[ok]
                rho = ev.spearman(ss, yy)
                rho = rho[0] if isinstance(rho, tuple) else rho
                r = ev.controlled_regression(ss, yy, cc)
                star = (" *" if r.p_value < 0.05 else "")
                print(f"{wlab:<14}{sname:<8}{rho:>+9.3f}{r.r2_controls:>11.3f}"
                      f"{r.delta_r2:>+9.3f}{r.f_stat:>8.2f}{r.p_value:>10.3g}"
                      f"{r.n:>5}{star}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
