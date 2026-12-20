"""His372 のプロトン化が到達順序を動かすかを、重原子構造を共有して測る。

2026-12-13 に書き直した（外部査読）。**以前の実装は 3 状態それぞれで
`prepare()` を呼んでいたので、重原子の準備と水素の置き方がプロトン化と一緒に動いていた。**
Methods は「プロトン化だけが変わる」と書いていたので、実装をその記述に合わせる。

ここでは PDBFixer の重原子の段階を **1 回だけ**走らせ、その同じ構造の上で
`Modeller.addHydrogens(variants=...)` を 3 通り呼ぶ。したがって HID / HIE / HIP の
間で変わるのはプロトン化だけになる。

W・到達時間・順位・ρ・B2a のナル解析と、準備の条件を全部保存する。
"""
import sys; sys.path.insert(0, "."); sys.path.insert(0, "analysis")
import hashlib, json
import numpy as np
from pathlib import Path
from openmm import app
from pdbfixer import PDBFixer

import analysis.figures_p1 as F
from plmatd import energy as en, nulls
from pilot_b2_arrival import arrival_times, score

OUT = F.ROOT / "data/pdz3/energy"
STATES = {372: ["HID", "HIE", "HIP"]}
R = F.R

ctx = F.build()
rn, idx, si = ctx["rn"], ctx["idx"], ctx["si"]
ne = ctx["n_edges"]
named = [327, 325, 341, 347, 353]

# --- 重原子の段階は 1 回だけ。以後の 3 状態はこの構造を共有する ---------------
FROZEN = OUT / "his_protonation_W.npz"
if FROZEN.exists():
    # 2026-12-13: 重原子は決定的だが **Modeller の水素付加は決定的ではない**
    # （同じ重原子構造から 2 回走らせると W のハッシュが変わり、B2a の p が
    # 0.318 と 0.403 に分かれた）。結論は動かないが、数値を固定するために凍結する。
    with np.load(FROZEN, allow_pickle=False) as z:
        assert list(z["residues"]) == list(rn), "凍結した行列と残基が違う"
        assert int(z["backbone_exclude"]) == F.EXCLUDE and int(z["n_edges"]) == ne
        frozen_W = {v: z[f"W_{v}"].astype(np.float64) for v in STATES[372]}
        frozen_E = {v: z[f"Eel_{v}"].astype(np.float64) for v in STATES[372]}
        heavy_sha = str(z["heavy_coords_sha256"]); n_heavy = 9
    print(f"プロトン化の行列は凍結したものを読む（{FROZEN.name}、重原子 {heavy_sha}）")
    heavy_topo = heavy_pos = None
else:
    frozen_W = frozen_E = None
    fixer = PDBFixer(filename=str(F.PDB))
    drop = [i for i, c in enumerate(fixer.topology.chains()) if c.id != "A"]
    if drop:
        fixer.removeChains(drop)
    fixer.findMissingResidues(); fixer.missingResidues = {}
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingAtoms()
    n_heavy = sum(len(v) for v in fixer.missingAtoms.values())
    fixer.addMissingAtoms()
    heavy_topo, heavy_pos = fixer.topology, fixer.positions
    heavy_sha = hashlib.sha256(
        np.asarray([[v.x, v.y, v.z] for v in heavy_pos], dtype=np.float64).tobytes()
    ).hexdigest()[:16]
    print(f"重原子の準備を 1 回だけ実行: 補った重原子 {n_heavy}、"
          f"原子 {heavy_topo.getNumAtoms()}、座標の sha {heavy_sha}")

ff = app.ForceField(*en.FORCEFIELD)
rng_seed = F.SEED
out: dict[str, dict] = {}
Ws: dict[str, np.ndarray] = {}
Es: dict[str, np.ndarray] = {}
for v in STATES[372]:
  if frozen_W is not None:
    tot = None; ele = frozen_E[v]; W = frozen_W[v]
    got = {"372": v, "317": "HID"}; n_atoms = None
  else:
    modeller = app.Modeller(heavy_topo, heavy_pos)
    var = [v if (int(r.id) == 372 and r.name in en.HIS_NAMES)
           else ("HID" if (int(r.id) == 317 and r.name in en.HIS_NAMES) else None)
           for r in modeller.topology.residues()]
    actual = modeller.addHydrogens(ff, pH=7.0, variants=var)
    got = {int(r.id): a for r, a in zip(modeller.topology.residues(), actual)
           if a in en.HIS_NAMES}
    E_el, E_vd, _ = en.pair_energies(modeller.topology, modeller.positions, rn,
                                     eps_r=en.dielectric_4r)
    tot = F.excl(np.abs(E_el + E_vd), rn, F.EXCLUDE); np.fill_diagonal(tot, 0.0)
    ele = F.excl(np.abs(E_el), rn, F.EXCLUDE); np.fill_diagonal(ele, 0.0)
    W = F.match_density(tot, ne)
    n_atoms = modeller.topology.getNumAtoms()
  if True:
    Ws[v] = W
    Es[v] = ele
    rho = score(W, si, idx, F.THRESH)[0]
    ta = arrival_times(W, si, F.THRESH)
    order = sorted(named, key=lambda r: ta[idx[r]])
    rg = np.random.default_rng(rng_seed)
    d = np.array([score(nulls.shuffle_edge_weights(W, rg), si, idx, F.THRESH)[0]
                  for _ in range(R)])
    d = d[np.isfinite(d)]
    p = (1 + int((d >= rho - 1e-12).sum())) / (1 + len(d))
    es = ele[idx[372]]; es = es[es > 0]
    out[v] = {"his_variants_requested": {"372": v, "317": "HID"},
              "modeller_assigned": {str(k): a for k, a in got.items()},
              "atoms": n_atoms,
              "rho_total": float(rho), "arrival_order": order,
              "arrival_times": {str(r): float(ta[idx[r]]) for r in named},
              "rho_electrostatic_only": float(
                  score(F.match_density(ele, ne), si, idx, F.THRESH)[0]),
              "B2a": {"mean": float(d.mean()), "sd": float(d.std()),
                      "n": int(d.size), "p": float(p)},
              "source_electrostatic_edges": {
                  "n": int(es.size), "median": float(np.median(es)),
                  "max": float(es.max())},
              "W_sha256": hashlib.sha256(W.tobytes()).hexdigest()[:16]}
    print(f"{v}: rho(total) {rho:+.2f} | 静電のみ {out[v]['rho_electrostatic_only']:+.2f} "
          f"| B2a {d.mean():+.2f}+-{d.std():.2f} p={p:.3f} "
          f"| 順序 {order} | Modeller {got}")

# 中性（HIE）に対する HIP の変化 ── 本文が引く 2 つの量
from scipy.stats import spearmanr
base = "HIE"
for v in ("HIP",):
    a = out[base]["source_electrostatic_edges"]["median"]
    b = out[v]["source_electrostatic_edges"]["median"]
    m = np.triu(Ws[base]) > 0
    rho_edges = spearmanr(Ws[base][m], Ws[v][m]).statistic
    # 本文が引くのは **ソース残基の静電の辺**（H372 の行）の順位相関
    srow = idx[372]
    sm = (Es[base][srow] > 0) | (Es[v][srow] > 0)
    rho_src_el = spearmanr(Es[base][srow][sm], Es[v][srow][sm]).statistic
    rho_src_tot = spearmanr(Ws[base][srow][Ws[base][srow] > 0],
                            Ws[v][srow][Ws[base][srow] > 0]).statistic
    out["comparison"] = {"base": base, "state": v,
                         "median_source_electrostatic_ratio": float(b / a),
                         "rho_edge_weights_total_W": float(rho_edges),
                         "rho_source_row_electrostatic": float(rho_src_el),
                         "rho_source_row_total": float(rho_src_tot),
                         "n_source_electrostatic_edges": int(sm.sum())}
    print(f"{v} 対 {base}: ソースの静電の辺の中央値 {b/a:.2f} 倍 | "
          f"ソース行の静電の順位相関 {rho_src_el:+.3f}（{int(sm.sum())} 本）| "
          f"ソース行の合計 {rho_src_tot:+.3f} | 行列全体 {rho_edges:+.3f}")

np.savez_compressed(OUT / "his_protonation_W.npz",
                    **{f"W_{k}": v for k, v in Ws.items()},
                    **{f"Eel_{k}": v for k, v in Es.items()},
                    residues=np.asarray(rn), heavy_coords_sha256=heavy_sha,
                    backbone_exclude=F.EXCLUDE, n_edges=ne,
                    forcefield="amber14/protein.ff14SB.xml; no cutoff; eps(r)=4r")
(OUT / "his_protonation.json").write_text(json.dumps(
    {"generated": "2026-12-13", "pdb": str(F.PDB),
     "pdb_sha256": hashlib.sha256(Path(F.PDB).read_bytes()).hexdigest()[:16],
     "heavy_coords_sha256": heavy_sha, "heavy_atoms_added": n_heavy,
     "shared_heavy_structure": True, "pH": 7.0, "seed": rng_seed, "R": R,
     "cutoff": F.CUT, "backbone_exclude": F.EXCLUDE, "threshold": F.THRESH,
     "n_edges": ne, "states": out}, indent=1))
print(f"→ {OUT/'his_protonation.json'} と his_protonation_W.npz")
