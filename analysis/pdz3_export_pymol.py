"""PDZ3 の拡散結果を PyMOL に書き出す。

**構造 W のみ（ESMC は使っていない）。** 1BE9 の Cα 接触 → L⁺ → φ / I_m / 経路分解。

書き出すのは 2 種類。どちらも
  * 全体    = 薄いリボン
  * 経路上の残基だけ = 原子（側鎖スティック + Cα 球）、色 = 強さ（赤 強い → 青 弱い）

  1. site_Im   : ソース = 結合面全体、強さ = I_m（経路上にいること）
  2. h372_i341 : ソース = H372、シンク = I341（ATD 2005 と同じ入口・出口）
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from plmatd import graph as g, viz
from plmatd.structure import contact_W
from pdz3_structure_diffusion import residue_atoms, PDB, ATD_PATH, ATD_EXTRA

OUT = ROOT / "analysis/pymol"
prot, ca = residue_atoms(PDB, "A", sidechain_only=True)
lig, _   = residue_atoms(PDB, "B", sidechain_only=False)
resnums  = sorted(ca); idx = {r:i for i,r in enumerate(resnums)}
ca_xyz   = np.array([ca[r] for r in resnums])
lig_xyz  = np.array([a for v in lig.values() for a in v])
site = [r for r in resnums
        if np.linalg.norm(np.array(prot[r])[:,None,:]-lig_xyz[None,:,:],axis=-1).min() < 5.0]

W = contact_W(ca_xyz, cutoff=7.8, decay=4.0)
P = g.pinv_laplacian(g.laplacian(W))
ATD_RES = set(ATD_PATH) | set(ATD_EXTRA)


def export(name, scores, path_res, *, source, sink=None, title,
           atom_style="sticks"):
    """経路上の残基だけを原子表示する図を 1 枚書き出す。

    scored PDB の B 因子は **表示する残基だけ**で 0-100 に正規化する。
    全残基で正規化すると、ソース近傍が外れ値になって他が全部青に潰れる。
    """
    # ソースとシンクは定義上 I_m が最大（注入量の半分）になるので色スケールから外す。
    # 入れると他の残基が全部青に潰れる。両者は緑/マゼンタの球で別に示す。
    ends = set(source) | set(sink or [])
    sub = {r: float(scores[idx[r]]) for r in path_res if r not in ends}
    pdb = viz.write_scored_pdb(PDB, OUT / f"{name}_scored.pdb", sub)
    labels = {r: (ATD_PATH.get(r) or ATD_EXTRA.get(r) or str(r)).split()[0]
              for r in path_res if r in ATD_RES}
    viz.write_pml_residues(
        OUT / f"{name}.py", pdb, sorted(path_res), sub,
        source_residues=source, sink_residues=sink,
        label_residues=labels, atom_style=atom_style, title=title,
    )
    print(f"\n{name}: 表示 {len(path_res)} 残基")
    for r in sorted(sub, key=lambda r: -sub[r])[:12]:
        mark = "  ← ATD 2005" if r in ATD_RES else ""
        print(f"   {r:4d}  {sub[r]:.4g}{mark}")


# --- 1. 結合面ソース、I_m 上位 25 残基 ---
phi1 = g.potential(P, [idx[r] for r in site], sink=None)
I1 = g.node_currents(g.edge_currents(W, phi1))
# ソース（結合面）自身とその配列隣接は除いて上位を取る（§5.1）
cand = [r for r in resnums if not any(abs(r - s) <= 1 for s in site)]
top1 = sorted(cand, key=lambda r: -I1[idx[r]])[:25]
export("pdz3_site_Im", I1, set(top1) | (ATD_RES & set(cand)),
       source=site, title="PDZ3  source = binding site  color = I_m  (structure W)")

# --- 2. H372 → I341、経路分解で実際に流れを担う残基だけ ---
phi2 = g.potential(P, idx[372], sink=idx[341])
F2 = g.edge_currents(W, phi2)
I2 = g.node_currents(F2)
paths = g.decompose_flow(F2, phi2, idx[372], idx[341], min_fraction=0.01)
on_path = {resnums[i] for p in paths[:8] for i in p.nodes}
export("pdz3_h372_i341", I2, on_path | ATD_RES,
       source=[372], sink=[341],
       title="PDZ3  H372 -> I341  color = node current  (structure W)")
print(f"\n（経路分解の上位 8 本が通る残基: {len(on_path)} 個）")

# --- 2b. 同じ内容を空間充填（VDW / CPK）で ---
export("pdz3_h372_i341_vdw", I2, on_path | ATD_RES,
       source=[372], sink=[341], atom_style="spheres",
       title="PDZ3  H372 -> I341  space-filling  (structure W)")

print("\n書き出し:")
for p in sorted(OUT.glob("*")):
    print("  ", p.relative_to(ROOT))
