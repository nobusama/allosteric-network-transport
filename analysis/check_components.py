"""連結成分が比較を壊していないかを確かめる（2026-11-22、外部査読の指摘 2）。

指摘: 配列隣接の除外で孤立残基が出るのは Methods に書いたが、**成分が変われば
一様シンクを置く残基集合も変わる**。閾値をまたぐ比較とグラフをまたぐ比較に効くので、
(a) ソース成分の大きさ、(b) シンクと評価残基がその成分に入っているか、
(c) 比較する残基集合が全セルで同一か、をコードで確かめる必要がある。

ここは**検証だけ**で新しい主張はしない。走らせて「全部入っている」なら本文に 1 文足す。
入っていないセルがあれば、その数値は引き直す。

実行: python analysis/check_components.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from plmatd import jacobian as jac  # noqa: E402
from plmatd.structure import contact_W_sidechain, sidechain_atoms  # noqa: E402
from pdz3_structure_diffusion import PDB, residue_atoms  # noqa: E402
from pilot_attention_artifact import seq_gap_profile_W  # noqa: E402
from pilot_ladder_matched import excl  # noqa: E402
from pilot_paths_three_ways import (  # noqa: E402
    CFG, DEVICE, MODEL, match_density, pdz3_sequence,
)
import pandas as pd  # noqa: E402

from pdz3_dmc_sources import (  # noqa: E402
    P_MINUS_2, ligand_source, load_chi, load_laursen,
)
from pilot_condition1 import XLSX  # noqa: E402

EXCLUDE = 2
ALPHA3 = list(range(394, 403))
CUTS = [float(c) for c in
        os.environ.get("PLMATD_CUTS", "5.5,5.75,6.0,6.5,7.0").split(",")]


def comps(W: np.ndarray) -> np.ndarray:
    _, lab = connected_components(csr_matrix(W > 0), directed=False)
    return lab


def main() -> int:
    print(__doc__)
    seq, rn = pdz3_sequence()
    idx = {r: i for i, r in enumerate(rn)}

    prot, _ = residue_atoms(PDB, "A", sidechain_only=True)
    lig, _ = residue_atoms(PDB, "B", sidechain_only=False)
    lx = np.array([a for v in lig.values() for a in v])
    dlig = {r: float(np.linalg.norm(np.array(prot[r])[:, None, :] - lx[None, :, :],
                                    axis=-1).min()) for r in rn}
    face = [r for r in rn if dlig[r] < 5.0]
    a3 = [r for r in ALPHA3 if r in idx]
    ligsrc, _ = ligand_source(rn, P_MINUS_2)
    chi = [int(r) for r in load_chi()["resnum"] if r in idx]
    lau = [int(r) for r in load_laursen()["resnum"] if r in idx]

    # DMS の評価集合 ── 実験値のある位置から、ソース（結合面）そのものを除いたもの。
    # 本文の 46 残基。C 末の尾（405–415）には実験値が無いので最初から入らない。
    _d = pd.read_excel(XLSX)
    _b = _d[_d.assay == "Binding"]
    _y = (_b[_b.energy_term == "dddg_delC"].groupby("Pos")["total_mean_kcal_mol"]
          .apply(lambda v: np.abs(v).mean()))
    dms_eval = [int(r) for r in _y.index if r in idx and r not in face]
    print(f"DMS の評価集合 {len(dms_eval)} 残基（{min(dms_eval)}–{max(dms_eval)}）")

    atoms, _ = sidechain_atoms(PDB, "A")
    with np.load(ROOT / "cache/J" / f"{MODEL}_pdz3_1be9A_{DEVICE}.npz",
                 allow_pickle=False) as z:
        assert str(z["sequence"]) == seq
        J = jac.jacobian_to_W(z["J"].astype(np.float32), CFG)

    # 7 つの比較。(名前, ソース, 成分内にあってほしい残基集合)
    cases = [
        ("arrival order (His372)", [372], [327, 325, 341, 347, 353]),
        ("flow decomposition", [372], [341]),
        ("DMS regression", face, dms_eval),
        ("distal-helix axis", a3, face),
        ("His372 axis", [372], chi),
        ("ligand axis", ligsrc, lau),
    ]

    worst = []
    for cut in CUTS:
        Wc = excl(contact_W_sidechain({r: atoms[r] for r in rn}, rn, cutoff=cut,
                                      decay=None), rn, EXCLUDE)
        ne = int((np.triu(Wc) > 0).sum())
        Wj = match_density(J, ne)
        graphs = {"contact": Wc, "language model": Wj,
                  "B8 position only": match_density(seq_gap_profile_W(Wj), ne)}
        for gname, W in graphs.items():
            lab = comps(W)
            n_c = lab.max() + 1
            iso = [rn[i] for i in range(len(rn))
                   if (lab == lab[i]).sum() == 1]
            print(f"\n{cut:.2f} Å  {gname:<17} 成分 {n_c}  孤立 {len(iso)} {iso}")
            for name, src, need in cases:
                csrc = {lab[idx[r]] for r in src}
                out = [r for r in need if lab[idx[r]] not in csrc]
                flag = "OK " if not out else "⚠  "
                print(f"   {flag}{name:<24} ソース成分 "
                      f"{sum((lab == c).sum() for c in csrc):>4} 残基 / "
                      f"外に出る評価残基 {len(out)}"
                      + (f" {out}" if out and len(out) <= 8 else ""))
                if out:
                    worst.append((cut, gname, name, out))

    print("\n" + "=" * 78)
    if worst:
        print(f"⚠ 成分の外に出る評価残基があるセルが {len(worst)} 個ある。"
              "その数値は引き直すか、除外を本文に明記する。")
    else:
        print("どのセルでも、評価する残基はすべてソースの成分の中にある。"
              "成分の違いは報告した数値に影響しない。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
