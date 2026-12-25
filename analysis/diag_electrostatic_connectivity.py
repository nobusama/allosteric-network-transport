"""静電だけの W が「到達 < 3」になる原因を特定する（2026-12-25、外部指摘を受けて）。

**経緯**

本文（Results）は、遮蔽のない静電グラフで到達順序が読めない理由を
「長距離 Coulomb が全残基を互いに結ぶので、前線が外向きに進まず、どこでもほぼ同時に
立ち上がる」と説明していた。外部の指摘は 2 点で、どちらも当たっていた：

  (1) 「3 残基未満」は全 115 残基ではなく **ATD の参照 5 残基**のこと
      （`pilot_b2_arrival.score()` の `ok.sum() >= 3`）。
  (2) 到達順序を読むグラフは **`match_density` で構造 W の辺数に揃えてある**ので、
      「全残基が互いに結ばれている」のは素の行列の性質であって、
      読み出しを計算したグラフの性質ではない。

**論理だけで決まること**

到達閾値 0.003 は成分内の平衡値 1/m より必ず小さい（最大でも 1/115 = 0.0087）。
よって**連結なグラフなら全残基が必ず到達する**。
「到達 < 3」は連結性の問題でしか起こりえない。

**この実行で測ること**

  (a) 密度を揃える前後の辺の本数、連結成分の数、H372 の成分サイズ
  (b) H372 と同じ成分にいる参照残基、閾値を超えた残基数、到達時間
  (c) H372 が辺を失う理由 ── 残した辺の |W| の下限と H372 の辺の |W|
  (d) 密度を揃えない素の行列での挙動（規約外。比較には使えないが、
      「静電は伝播しない」が素の行列については成り立たないことの記録）

**凍結ファイルは読むだけで書かない**（`data/pdz3/energy/energy_W_frozen.npz`）。
これは対照の追加であって判定基準は動かしていない。
水素付加は非決定的なので |W| の細部は走るたびに動くが、
**連結性と H372 の次数は、どのペアの |E| が最大かで決まるので安定している。**
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from plmatd import energy as en  # noqa: E402
from pdz3_structure_diffusion import residue_atoms, PDB  # noqa: E402
from pilot_paths_three_ways import match_density, structure_W, structure_label  # noqa: E402
from pilot_time_evolution import ATD_ORDER, SOURCE, arrival_times  # noqa: E402
from pilot_paths_three_ways import CFG  # noqa: E402

# 本文の比較（はしごの段）と同じ配列隣接の除外。凍結 config から取る。
# 2026-12-25 の査読まで 1 に固定されており、本文の条件（2）と食い違っていた。
EXC = int(CFG.backbone_exclude)

THRESH = 0.003

VARIANTS = (("ε(r)=4r（主）", en.dielectric_4r),
            ("ε=1 真空", en.dielectric_const(1.0)),
            ("ε=78 一様", en.dielectric_const(78.0)))


def main() -> int:
    sc, _ = residue_atoms(PDB, "A", sidechain_only=True)
    rn = sorted(sc)
    n = len(rn)
    idx = {r: i for i, r in enumerate(rn)}
    si = idx[SOURCE]
    gap = np.abs(np.subtract.outer(rn, rn))

    Wc1 = structure_W(rn).copy()
    Wc1[gap <= EXC] = 0.0
    n_edges = int((np.triu(Wc1, 1) > 0).sum())

    Xa = {r: np.array(v) for r, v in sc.items()}
    D3 = np.zeros((n, n))
    for a in range(n):
        for b in range(a + 1, n):
            D3[a, b] = D3[b, a] = np.linalg.norm(
                Xa[rn[a]][:, None] - Xa[rn[b]][None], axis=-1).min()

    print(f"PDZ3 {n} 残基 / ソース {SOURCE} (H372) / 構造 W = {structure_label()}"
          f" の辺 {n_edges} 本（隣接 |i−j| <= {EXC} を除外）")
    print(f"参照 5 残基 {list(ATD_ORDER)} / 閾値 {THRESH}")
    print("連結なら成分内平衡 1/m >= 1/115 = 0.0087 > 閾値 なので全残基が到達する\n")

    topo, pos, pinfo = en.prepare(Path(PDB), chain="A", ph=7.0)
    print("--- 前処理（pdbfixer, Amber14 ff14SB）---")
    for k, v in pinfo.items():
        print(f"    {k}: {v}")
    print("    H372 の残基名:",
          [r.name for r in topo.residues() if r.id == str(SOURCE)])
    print()

    iu = np.triu_indices(n, 1)
    rows = []
    for dlab, dfun in VARIANTS:
        E_el, E_vd, _ = en.pair_energies(topo, pos, rn, eps_r=dfun)
        for comp, E in (("静電", E_el), ("合計", E_el + E_vd)):
            W = en.energy_W(E, rn, backbone_exclude=EXC)
            raw = int((np.triu(W, 1) > 0).sum())
            WD = match_density(W, n_edges)
            ncomp, lab = connected_components(
                csr_matrix((WD > 0).astype(int)), directed=False)
            msize = int((lab == lab[si]).sum())
            in_src = [r for r in ATD_ORDER if lab[idx[r]] == lab[si]]
            ta = arrival_times(WD, si, THRESH)
            reached = int(np.isfinite(ta).sum())
            reached5 = sum(bool(np.isfinite(ta[idx[r]])) for r in ATD_ORDER)
            deg = int((WD[si] > 0).sum())

            name = f"{comp} {dlab}"
            rows.append((name, raw, int((np.triu(WD, 1) > 0).sum()),
                         ncomp, msize, deg, len(in_src), reached, reached5))
            print(f"### {name}")
            print(f"    素の辺 {raw} → 密度を揃えて {int((np.triu(WD, 1) > 0).sum())}")
            print(f"    連結成分 {ncomp} 個 / H372 の成分サイズ {msize}"
                  f" / H372 の次数 {deg}")
            print(f"    H372 と同成分の参照残基 {in_src}（5 個中 {len(in_src)}）")
            print(f"    閾値を超えた残基 {reached}/{n} / 参照 5 残基のうち {reached5}")
            if reached5 == 5:
                pub = np.array([ATD_ORDER[r] for r in ATD_ORDER])
                ours = np.array([ta[idx[r]] for r in ATD_ORDER])
                print(f"    ρ(ATD) = {spearmanr(pub, ours).statistic:+.2f}"
                      f" / 到達時間 "
                      + str({r: f"{ta[idx[r]]:.3g}" for r in ATD_ORDER}))
            print()

    print("=" * 100)
    print(f"{'W':<18}{'素の辺':>8}{'揃えた後':>9}{'成分':>6}{'H372成分':>9}"
          f"{'H372次数':>9}{'同成分の参照':>13}{'到達/115':>10}{'参照到達':>9}")
    print("-" * 100)
    for r in rows:
        print(f"{r[0]:<18}{r[1]:>8}{r[2]:>9}{r[3]:>6}{r[4]:>9}"
              f"{r[5]:>9}{r[6]:>13}{r[7]:>10}{r[8]:>9}")

    # ---- (c) H372 が辺を失う理由 ----
    print("\n" + "=" * 100)
    print("### (c) なぜ H372 が辺を失うか（ε=1 真空、静電のみ）")
    E_el, _, _ = en.pair_energies(topo, pos, rn, eps_r=en.dielectric_const(1.0))
    W = en.energy_W(E_el, rn, backbone_exclude=EXC)
    top = np.argsort(W[iu])[::-1][:n_edges]
    cE = Wc1[iu] > 0
    print(f"    残した {n_edges} 本: |W| 最小 {W[iu][top].min():.1f}"
          f" / 側鎖距離 中央 {np.median(D3[iu][top]):.1f} Å"
          f" / 非接触 {int((~cE[top]).sum())}/{n_edges}"
          f" / |i−j| 中央 {np.median(gap[iu][top]):.0f}")
    src_edges = W[si][W[si] > 0]
    print(f"    H372 の辺: |W| 中央 {np.median(src_edges):.3f}"
          f" / 最大 {src_edges.max():.1f} ── 残した辺の下限に届かない")
    print("    → pH 7 で H372 は中性なので、荷電残基どうしのペアに全部負ける")

    # ---- (d) 密度を揃えない素の行列（規約外） ----
    print("\n" + "=" * 100)
    print("### (d) 密度を揃えない素の行列（規約外。他の段とは比較できない）")
    ta = arrival_times(W, si, THRESH)
    fin = np.isfinite(ta)
    print(f"    到達 {int(fin.sum())}/{n} / 参照 5 残基のうち "
          f"{sum(bool(np.isfinite(ta[idx[r]])) for r in ATD_ORDER)}")
    if fin.sum() > 2:
        t = ta[fin]
        pub = np.array([ATD_ORDER[r] for r in ATD_ORDER])
        ours = np.array([ta[idx[r]] for r in ATD_ORDER])
        print(f"    到達時間 λ₂t: 最小 {t.min():.3g} / 中央 {np.median(t):.3g}"
              f" / 最大 {t.max():.3g}"
              f"（ソース H372 を除く最小 {np.min(np.delete(t, si)):.3g}、"
              f"広がり {t.max() / np.min(np.delete(t, si)):.0f} 倍）")
        print(f"    ρ(ATD) = {spearmanr(pub, ours).statistic:+.2f}"
              f" / ρ(到達時間, ソースからの側鎖距離) = "
              f"{spearmanr(ta[fin], D3[si][fin]).statistic:+.3f}")
        print("    → 素の行列では前線は外向きに進む。"
              "「どこでもほぼ同時に立ち上がる」は起きていない")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
