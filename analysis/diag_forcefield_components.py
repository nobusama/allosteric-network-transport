"""力場の 3 成分（静電のみ / vdW のみ / 合計）を**凍結した行列**で照合する
（2026-12-26。初版は同日の外部監査で数値が再現しないことが判明したため書き直した）。

**なぜ要るか**

本文は「vdW だけで合計と同じ +0.87、静電だけでは +0.21」と書いていたが、
`+0.21` は Modeller 経路、`+0.87` は pdbfixer のはしごと**別々の準備の値**だった。
静電のみは水素の置き方に敏感なので、3 つを 1 文に並べると条件の寄せ集めになる。

**初版（同日）の失敗 ── これがこのスクリプトを書き直した理由**

初版は準備をその場で走らせて結果を印字するだけだった。**水素付加が決定的でない**ので、
本文に引いた 1 回目の実行と、公開用に作り直した 2 回目のログが食い違った
（vdW の 7.0 Å が +0.87 と +0.79 / +0.67、静電の 6.5 Å が +0.31 と +0.21 など）。
**同じ失敗を塞ぐ唯一の方法は行列を凍結すること**で、`pilot_his_protonation.py` が
2026-12-13 に同じ理由で採った方式に揃えた：重原子の段階は 1 回だけ走らせ、
3 状態はその構造を共有し、できた行列を npz に保存する。**以後はそれを読む。**
本文の数値も公開ログも同じ npz から出るので、食い違いようがない。

**この実行で測ること**

凍結した静電・vdW・合計の 3 つの行列を、閾値の格子 5 点それぞれで接触グラフの辺数に
揃え、ATD の公表順序との Spearman を測る。各条件の到達時刻も印字する
（同順位があると相関が 30 種類の値から外れるため、見えるようにしておく）。

**参照 5 残基すべてが到達した条件でしか相関を報告しない。** 初版は 3 残基以上で
報告していたが、4 残基の相関と 5 残基の相関は別の量なので並べられない。
到達しなかったこと自体は結果なので `4/5 reached` として残す。

配列隣接の除外と密度の基準は凍結 config から取る。はしごの凍結ファイル
（`energy_W_frozen.npz`）は読まないし書かない。これは対照の追加であって
判定基準は動かしていない。
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from plmatd import energy as en  # noqa: E402
from plmatd.structure import sidechain_atoms, contact_W_sidechain  # noqa: E402
from pdz3_structure_diffusion import PDB, residue_atoms  # noqa: E402
from pilot_paths_three_ways import match_density, CFG  # noqa: E402
from pilot_time_evolution import ATD_ORDER, SOURCE, arrival_times  # noqa: E402

EXC = int(CFG.backbone_exclude)
THRESH = 0.003
CUTS = [5.5, 5.75, 6.0, 6.5, 7.0]
STATES = ("HID", "HIE", "HIP")
COMPONENTS = (("el", "electrostatic"), ("vd", "van der Waals"), ("tot", "total"))
FROZEN = ROOT / "data/pdz3/energy/forcefield_components_W.npz"


def _sha(a: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(a, dtype=np.float64).tobytes()).hexdigest()[:16]


def build_or_load(rn: list[int]) -> tuple[dict, dict]:
    """3 状態 × 3 成分の行列を凍結ファイルから読む。無ければ作って保存する。

    重原子の段階は 1 回だけ走らせ、3 状態はその構造を共有する
    （プロトン化だけが変わる形にするため）。水素付加はそれでも決定的ではないので、
    できた行列を保存して以後はそれを読む。
    """
    if FROZEN.exists():
        with np.load(FROZEN, allow_pickle=False) as z:
            assert list(z["residues"]) == list(rn), "凍結した行列と残基が違う"
            assert int(z["backbone_exclude"]) == EXC, "除外条件が違う"
            M = {(s, k): z[f"{s}_{k}"].astype(np.float64)
                 for s in STATES for k, _ in COMPONENTS}
            meta = {"行列の出どころ": f"凍結ファイル {FROZEN.name}",
                    "重原子座標の sha256": str(z["heavy_coords_sha256"]),
                    "水素付加後の座標の sha256": {
                        s: str(z[f"hpos_sha_{s}"]) for s in STATES}}
        return M, meta

    from openmm import app
    from pdbfixer import PDBFixer

    fixer = PDBFixer(filename=str(PDB))
    drop = [i for i, c in enumerate(fixer.topology.chains()) if c.id != "A"]
    if drop:
        fixer.removeChains(drop)
    fixer.findMissingResidues()
    fixer.missingResidues = {}
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingAtoms()
    n_heavy = sum(len(v) for v in fixer.missingAtoms.values())
    fixer.addMissingAtoms()
    heavy_topo, heavy_pos = fixer.topology, fixer.positions
    heavy_sha = _sha(np.asarray([[v.x, v.y, v.z] for v in heavy_pos]))

    ff = app.ForceField(*en.FORCEFIELD)
    M: dict = {}
    store: dict = {"residues": np.asarray(rn),
                   "backbone_exclude": EXC,
                   "heavy_coords_sha256": heavy_sha}
    hsha: dict[str, str] = {}
    for s in STATES:
        modeller = app.Modeller(heavy_topo, heavy_pos)
        var = [s if (int(r.id) == SOURCE and r.name in en.HIS_NAMES)
               else ("HID" if (int(r.id) == 317 and r.name in en.HIS_NAMES)
                     else None)
               for r in modeller.topology.residues()]
        modeller.addHydrogens(ff, pH=7.0, variants=var)
        E_el, E_vd, _ = en.pair_energies(modeller.topology, modeller.positions,
                                         rn, eps_r=en.dielectric_4r)
        hsha[s] = _sha(np.asarray([[v.x, v.y, v.z] for v in modeller.positions]))
        for key, E in (("el", E_el), ("vd", E_vd), ("tot", E_el + E_vd)):
            W = en.energy_W(E, rn, backbone_exclude=EXC)
            M[(s, key)] = W
            store[f"{s}_{key}"] = W
        store[f"hpos_sha_{s}"] = hsha[s]
    FROZEN.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FROZEN, **store)
    return M, {"行列の出どころ": f"新たに作って {FROZEN.name} に凍結"
                                f"（補った重原子 {n_heavy}）",
               "重原子座標の sha256": heavy_sha,
               "水素付加後の座標の sha256": hsha}


def rho_arrival(W: np.ndarray, si: int, rn: list[int]):
    """参照 5 残基**すべて**が到達したときだけ Spearman を返す。

    返り値は (rho か nan, 到達した参照残基の数, 到達時刻の dict)。
    4 残基の相関は 5 残基の相関とは別の量なので報告しない（2026-12-26）。
    """
    idx = {r: i for i, r in enumerate(rn)}
    t = arrival_times(W, si, THRESH)
    named = list(ATD_ORDER)
    ta = {r: float(t[idx[r]]) for r in named}
    ok = [r for r in named if np.isfinite(ta[r])]
    if len(ok) != len(named):
        return float("nan"), len(ok), ta
    pub = np.array([ATD_ORDER[r] for r in named])
    obs = np.array([ta[r] for r in named])
    return float(spearmanr(pub, obs).statistic), len(ok), ta


def main() -> int:
    sc, _ = residue_atoms(PDB, "A", sidechain_only=True)
    rn = sorted(sc)
    idx = {r: i for i, r in enumerate(rn)}
    si = idx[SOURCE]
    gap = np.abs(np.subtract.outer(rn, rn))
    atoms, _ = sidechain_atoms(PDB, "A")

    print(f"PDZ3 {len(rn)} 残基 / ソース {SOURCE} (H372) / 到達閾値 {THRESH}")
    print(f"配列隣接の除外 |i−j| <= {EXC}（凍結 config）、"
          f"密度は同じ除外をかけた接触グラフの辺数に揃える")
    print(f"誘電率 ε(r)=4r（本文の主）、格子 {CUTS}")
    print("重原子の準備は 1 回だけ。3 状態はその構造を共有し、317 は常に HID")
    print("参照 5 残基が揃わない条件では相関を報告しない\n")

    M, meta = build_or_load(rn)
    for k, v in meta.items():
        print(f"    {k}: {v}")
    print()

    rows: list[tuple] = []
    for s in STATES:
        print(f"=== 372 = {s} ===")
        print(f"   {'閾値':>6} {'辺数':>6}  " +
              "".join(f"{lab:>18}" for _, lab in COMPONENTS))
        for cut in CUTS:
            Wc = contact_W_sidechain({r: atoms[r] for r in rn}, rn,
                                     cutoff=cut, decay=None)
            Wc[gap <= EXC] = 0.0
            ne = int((np.triu(Wc, 1) > 0).sum())
            cells, detail = [], []
            for key, lab in COMPONENTS:
                r, nreach, ta = rho_arrival(match_density(M[(s, key)], ne),
                                            si, rn)
                if np.isnan(r):
                    cells.append(f"{nreach}/5 reached")
                else:
                    tie = len({round(v, 12) for v in ta.values()}) < len(ta)
                    cells.append(f"{r:+.2f}" + (" (tie)" if tie else ""))
                rows.append((s, cut, lab, r, nreach))
                detail.append((lab, ta))
            print(f"   {cut:>6.2f} {ne:>6}  " +
                  "".join(f"{c:>18}" for c in cells))
            for lab, ta in detail:
                shown = "  ".join(
                    f"{r}:{('%.3e' % v) if np.isfinite(v) else '---'}"
                    for r, v in ta.items())
                print(f"       到達時刻 {lab:<14} {shown}")
        print()

    print("=== 集計（参照 5 残基すべてが到達した条件のみ）===")
    for _, lab in COMPONENTS:
        got = [r for (_, _, c, r, n) in rows if c == lab and n == 5]
        skipped = sum(1 for (_, _, c, _, n) in rows if c == lab and n != 5)
        if got:
            vals = sorted({round(v, 2) for v in got}, reverse=True)
            counts = {v: sum(1 for g in got if round(g, 2) == v) for v in vals}
            print(f"   {lab:<14} {len(got)}/{len(STATES)*len(CUTS)} 条件: "
                  + ", ".join(f"{v:+.2f}×{counts[v]}" for v in vals))
        else:
            print(f"   {lab:<14} 報告できる条件なし")
        if skipped:
            print(f"   {'':<14} 残り {skipped} 条件は参照 5 残基が揃わないので報告しない")
    print("\n本文に書くのは、この集計の範囲で成り立つことだけ。"
          "条件ごとに値が割れている場合は範囲で書く。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
