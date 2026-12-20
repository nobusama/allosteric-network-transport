"""経路分解の上位 k 本を 1 本ずつ、分子表面（surface）で「導管」として描く。

    python3 analysis/pdz3_path_surface.py [順位...]      例: 1 2 4

構造 W のみ（ESMC は使っていない）。H372 → I341 の 2 端子回路を
`decompose_flow` で経路に分け、指定した順位の経路**だけ**を表面で出す。

色は残基ごとのノード電流 I_m（赤 = 強い → 青 = 弱い）。
ソース H372 = 緑、シンク I341 = マゼンタ。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from plmatd import graph as g, viz  # noqa: E402
from plmatd.structure import contact_W  # noqa: E402
from pdz3_structure_diffusion import residue_atoms, PDB, ATD_PATH, ATD_EXTRA  # noqa: E402

OUT = ROOT / "analysis/pymol"
SRC, SNK = 372, 341

prot, ca = residue_atoms(PDB, "A", sidechain_only=True)
rn = sorted(ca)
idx = {r: i for i, r in enumerate(rn)}
W = contact_W(np.array([ca[r] for r in rn]), cutoff=7.8, decay=4.0)
P = g.pinv_laplacian(g.laplacian(W))

phi = g.potential(P, idx[SRC], sink=idx[SNK])
F = g.edge_currents(W, phi)
I = g.node_currents(F)
paths = g.decompose_flow(F, phi, idx[SRC], idx[SNK], min_fraction=0.0)
total = sum(p.flow for p in paths)
ATD_RES = set(ATD_PATH) | set(ATD_EXTRA)

args = sys.argv[1:]
multi = int(args[args.index("--multi") + 1]) if "--multi" in args else None
ranks = [int(a) for a in args if a.isdigit()][: None if multi is None else 0]
if multi is None and not ranks:
    ranks = [1]
for k in ranks:
    p = paths[k - 1]
    res = [rn[i] for i in p.nodes]
    frac = p.flow / total * 100
    # ソース・シンクは I_m が定義上最大なので色スケールから外す
    sub = {r: float(I[idx[r]]) for r in res if r not in (SRC, SNK)}
    name = f"pdz3_path{k}"
    pdb = viz.write_scored_pdb(PDB, OUT / f"{name}_scored.pdb", sub)
    labels = {r: (ATD_PATH.get(r) or ATD_EXTRA.get(r) or f"{r}") for r in res}
    labels = {r: v.split()[0] for r, v in labels.items()}
    viz.write_pml_residues(
        OUT / f"{name}.py", pdb, res, sub,
        source_residues=[SRC], sink_residues=[SNK],
        label_residues=labels, atom_style="surface",
        title=f"PDZ3  path #{k}  ({frac:.2f}% of H372->I341 flow)",
    )
    hit = [r for r in res if r in ATD_RES and r not in (SRC, SNK)]
    print(f"経路 #{k}: {frac:5.2f}%  {' → '.join(map(str, res))}"
          + (f"   ← ATD 2005 の {hit}" if hit else ""))
    print(f"   → {OUT / (name + '.py')}")


# --- 上位 N 本を 1 枚に重ねた図（--multi N） ---
if multi is not None:
    N = multi
    sel = [(k + 1, [rn[i] for i in paths[k].nodes], paths[k].flow / total * 100)
           for k in range(N)]
    viz.write_pml_multipath(
        OUT / f"pdz3_top{N}.py", PDB, sel,
        source=SRC, sink=SNK,
        title=f"PDZ3  H372 -> I341  top {N} paths "
              f"({sum(f for _, _, f in sel):.1f}% of total flow, {len(paths)} paths in all)",
    )
    print(f"\n上位 {N} 本（合計 {sum(f for _, _, f in sel):.1f}% / 全 {len(paths)} 本）"
          f"\n   → {OUT / f'pdz3_top{N}.py'}")
