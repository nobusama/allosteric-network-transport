"""PDZ3 ── エネルギーの W を作り、B2a をかける（2026-11-20、user の指示）。

**問い（user）**

    「接触だけでなく、エネルギー計算でつながることもあるんじゃないの。エネルギーでつながる。」

これまでの結論「伝達は接触トポロジーで決まる」は、試した W が**すべて接触的な対象**
だったので、厳密には「接触的な対象の中では」という限定がつく。
エネルギーの W は (i) 接触していないペアにも辺が立ち、(ii) 重みが大きく不均等になるので、
**いまの主張のいちばん危ない穴**である。

**二値の構造 W では B2a が退化する**（重みが全部 1 なのでシャッフルが恒等写像、§5.18）。
エネルギー W は連続値なので **B2a が復活する** ── だから
**「トポロジーか、重みか」を正面から切り分けられる。**

作り方とプロトコルは `plmatd/energy.py` の docstring に計算の前に固定した。

**この実行で測ること**

  (1) **エネルギー W は接触 W にない辺を持つか** ── 本数、配列隔たり、3D 距離の分布
  (2) **重みは本当に不均等か** ── 接触 W の辺の上での重みの分布、接触 W との順位相関
  (3) **B2a（本題）** ── ATD 2005 の到達順序 ρ について、辺を保って重みだけシャッフルする。
      併せて B2b（次数のみ）・B2c（トポロジー破壊）・B8（位置のみ）を同じ表に置く。
      **これは `pilot_b2_arrival.py` と完全に同じ表**なので、構造 W・Jacobian の行と直接比べられる

**判定（事前に宣言する）**

* B2a の片側 p < 0.05 なら、**エネルギーの重みが順序を決めている** ──
  「トポロジーが決める」という §2 の結論を**弱める必要がある**（重みが効かないという結果は
  「距離減衰という間違った重み」の話だったことになる）
* B2a が非有意なら、**エネルギーという物理的に正しい重みでもトポロジーが支配する** ──
  結論が大幅に強くなる（接触的でない対象でも成り立つ）

どちらに転んでも決着する。**この宣言は結果を見てから書き換えない。**
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from plmatd import energy as en, nulls  # noqa: E402
from pdz3_structure_diffusion import residue_atoms, PDB  # noqa: E402
from pilot_attention_artifact import seq_gap_profile_W  # noqa: E402
from pilot_b2_arrival import random_topology, score  # noqa: E402
from pilot_paths_three_ways import match_density, pdz3_sequence, structure_W, structure_label  # noqa: E402
from pilot_time_evolution import ATD_ORDER, OFF_PATH, SOURCE  # noqa: E402

R = 200
SEED = 20261120

# ヒスチジンのプロトン化状態の感度確認（§5.31 の [S]）。
#   PLMATD_HIS="372:HIP" のように渡す。既定（空）は pdbfixer の自動判定＝主の結果。
import os as _os  # noqa: E402

HIS_VARIANTS = {int(k): v for k, v in
                (s.split(":") for s in
                 _os.environ.get("PLMATD_HIS", "").replace(" ", "").split(",") if s)}
THRESH = 0.003        # 到達が測れる唯一の閾値（0.01/0.03 は到達残基 < 3、§2）
DIELECTRICS = (("ε(r)=4r（主）", en.dielectric_4r),
               ("ε=1 真空", en.dielectric_const(1.0)),
               ("ε=78 一様", en.dielectric_const(78.0)))


def main() -> int:
    print(__doc__)
    print("=" * 96)
    seq, rn = pdz3_sequence()
    idx = {r: i for i, r in enumerate(rn)}
    n = len(rn)
    si = idx[SOURCE]
    iu = np.triu_indices(n, k=1)

    # ---- 参照：構造 W（既存の定義）----
    Wc = structure_W(rn)
    n_edges = int((Wc[iu] > 0).sum())
    gap = np.abs(np.subtract.outer(np.array(rn), np.array(rn)))
    # 側鎖重原子の最短距離（3D）
    sc, _ = residue_atoms(PDB, "A", sidechain_only=True)
    from plmatd.structure import sidechain_atoms
    at, _ = sidechain_atoms(PDB, "A")
    D3 = np.zeros((n, n))
    for a in range(n):
        Xa = at[rn[a]]
        for b in range(a + 1, n):
            D3[a, b] = D3[b, a] = float(
                np.linalg.norm(Xa[:, None] - at[rn[b]][None], axis=-1).min())

    print(f"PDZ3 {n} 残基 / ソース {SOURCE} (H372) / 構造 W = {structure_label()}"
          f" の辺 {n_edges} 本")
    print(f"ATD 2005 の公表順序 {ATD_ORDER} / 経路外の対照 {OFF_PATH}")
    print(f"B2a は R = {R} 回、seed = {SEED}、閾値 {THRESH}\n")

    # ---- 力場の前処理 ----
    t0 = time.time()
    topo, pos, pinfo = en.prepare(Path(PDB), chain="A", ph=7.0,
                                  his_variants=HIS_VARIANTS or None)
    print("--- 前処理（pdbfixer, Amber14 ff14SB）---")
    for k, v in pinfo.items():
        print(f"    {k}: {v}")
    his = [f"{r.name}{r.id}" for r in topo.residues() if r.name.startswith("HI")]
    print(f"    ヒスチジンのプロトン化: {' '.join(his)}")
    print(f"    （H372 = {[h for h in his if h.endswith('372')] or '見つからない'}）")

    results: dict[str, np.ndarray] = {}
    for dlab, dfun in DIELECTRICS:
        E_el, E_vd, einfo = en.pair_energies(topo, pos, rn, eps_r=dfun)
        if dlab.startswith("ε(r)"):
            print(f"    {einfo}")
        for comp, E in (("静電", E_el), ("vdW", E_vd), ("合計", E_el + E_vd)):
            if comp == "vdW" and not dlab.startswith("ε(r)"):
                continue          # vdW は誘電率に依らないので 1 回だけ
            results[f"{comp} {dlab}" if comp != "vdW" else "vdW"] = \
                en.energy_W(E, rn, backbone_exclude=1)
    print(f"    所要 {time.time() - t0:.0f} 秒\n")

    # 構造 W も同じ隣接除外をかけた対照を作る
    Wc1 = Wc.copy()
    Wc1[gap <= 1] = 0.0

    # ---- (1) 接触 W にない辺を持つか / (2) 重みの不均等さ ----
    print("=" * 96)
    print("### (1)(2) エネルギー W は接触 W と何が違うか（密度を揃える前の素の行列）")
    print("=" * 96)
    cE = Wc1[iu] > 0
    print(f"{'W':<22}{'ρ(W, 接触)':>12}{'ρ(W, 3D)':>11}{'ρ(W,|i−j|)':>12}"
          f"{'上位 N 本中 接触でない':>22}{'その 3D 距離 中央':>18}")
    print("  " + "-" * 94)
    for k, W in results.items():
        w = W[iu]
        top = np.argsort(-w)[:n_edges]
        non = top[~cE[top]]
        med = f"{np.median(D3[iu][non]):.1f} Å" if len(non) else "—"
        print(f"{k:<22}{spearmanr(w, cE.astype(float)).statistic:>+12.3f}"
              f"{spearmanr(w, D3[iu]).statistic:>+11.3f}"
              f"{spearmanr(w, gap[iu]).statistic:>+12.3f}"
              f"{f'{len(non)}/{n_edges}':>22}{med:>18}")
    print("  （参考：接触 W は二値なので ρ(W, 接触) = +1.000、重みの不均等さはゼロ）\n")

    # 接触 W の辺の上での重みの散らばり
    print("  接触 W の辺の上での重みの散らばり（効く余地があるか）")
    for k, W in results.items():
        v = W[iu][cE]
        v = v[v > 0]
        if v.size:
            print(f"    {k:<22} 中央 {np.median(v):9.3f} / 四分位比 "
                  f"{np.percentile(v, 75) / max(np.percentile(v, 25), 1e-12):7.2f} 倍"
                  f" / 最大/中央 {v.max() / np.median(v):8.1f} 倍")
    print()

    # ---- (3) B2a：本題 ----
    print("=" * 96)
    print("### (3) B2a ── 辺を保って重みだけシャッフルする（本題）")
    print("=" * 96)
    rng = np.random.default_rng(SEED)
    WD = {k: match_density(v, n_edges) for k, v in results.items()}
    WD["構造(参照, 隣接除外)"] = Wc1
    print(f"{'W':<22}{'ナルモデル':<22}{'ρ(ATD)':>18}{'Y392 順位':>11}{'片側 p':>9}")
    print("  " + "-" * 82)
    for k, W in WD.items():
        rho0, off0, nfin = score(W, si, idx, THRESH)
        if not np.isfinite(rho0):
            print(f"{k:<22}{'（本物）':<22}{'測れない（到達 < 3）':>18}"
                  f"{'—':>11}{'—':>9}")
            continue
        print(f"{k:<22}{'（本物）':<22}{rho0:>+18.2f}{off0:>11.0f}{'—':>9}"
              f"   到達 {nfin} 残基")
        binary = len(np.unique(W[W > 0])) == 1
        for lab, maker in (("B2a 重みシャッフル",
                            lambda: nulls.shuffle_edge_weights(W, rng)),
                           ("B2c トポロジー破壊",
                            lambda: random_topology(W, rng))):
            if lab.startswith("B2a") and binary:
                print(f"{'':<22}{lab:<22}{'退化（二値）':>18}{'—':>11}{'—':>9}")
                continue
            rs, offs = [], []
            for _ in range(R):
                r, o, _ = score(maker(), si, idx, THRESH)
                if np.isfinite(r):
                    rs.append(r)
                if np.isfinite(o):
                    offs.append(o)
            rs = np.array(rs)
            if rs.size == 0:
                print(f"{'':<22}{lab:<22}{'測れない':>18}{'—':>11}{'—':>9}")
                continue
            p = (1 + int((rs >= rho0 - 1e-12).sum())) / (1 + len(rs))
            om = f"{np.mean(offs):.0f}" if offs else "—"
            print(f"{'':<22}{lab:<22}"
                  f"{f'{rs.mean():+.2f} ± {rs.std():.2f}':>18}{om:>11}{p:>9.3g}"
                  f"   最大 {rs.max():+.2f} / {len(rs)} 回")
        for lab, Wn in (("B2b 強さ保存（次数のみ）",
                         match_density(nulls.strength_preserving_null(W), n_edges)),
                        ("B8 配列隔たりのみ",
                         match_density(seq_gap_profile_W(W), n_edges))):
            r, o, _ = score(Wn, si, idx, THRESH)
            print(f"{'':<22}{lab:<22}"
                  f"{(f'{r:+.2f}' if np.isfinite(r) else '測れない'):>18}"
                  f"{(f'{o:.0f}' if np.isfinite(o) else '—'):>11}{'—':>9}")
        print()

    print("=" * 96)
    print(f"所要 {time.time() - t0:.0f} 秒")
    print("【判定の宣言（計算の前に固定、結果を見て書き換えない）】")
    print("  B2a 片側 p < 0.05 → エネルギーの重みが順序を決めている。§2 の結論を弱める必要がある")
    print("  B2a 非有意        → 物理的に正しい重みでもトポロジーが支配する。結論が強くなる")
    print("【限界】静的な 1 枚の構造の上のエネルギーなので、構造変化を伴うアロステリーには届かない")
    print("（§5.15 の限界はそのまま）。MD は行わない（§2 の決定）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
