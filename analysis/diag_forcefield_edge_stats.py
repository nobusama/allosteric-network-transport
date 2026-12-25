"""力場グラフの記述統計 ── 本文の「重みが効く余地はあった」を支える 4 つの値（2026-12-25）。

本文が報告するのは、はしごの段の比較に使う条件（配列隣接の除外と、同じ除外をかけた
接触グラフの辺数に密度を揃える規約）での次の 4 つで、閾値の格子にわたる範囲として書く。

  * 接触グラフの辺でない辺の割合
  * 接触グラフの辺の上での重みの四分位比
  * 同じく最大/中央
  * 接触でない辺の、配列上の隔たりの中央

**水素の付加は非決定的なので、凍結した行列 `data/pdz3/energy/energy_W_frozen.npz` を読む。**
素の行列から作り直すと値はわずかに動く（本文の範囲は閾値にわたるもので、準備にわたるものではない）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from pdz3_structure_diffusion import residue_atoms, PDB  # noqa: E402
from pilot_paths_three_ways import CFG, structure_W, structure_label  # noqa: E402

FROZEN = ROOT / "data/pdz3/energy/energy_W_frozen.npz"


def main() -> int:
    z = np.load(FROZEN, allow_pickle=False)
    W = z["W"]
    rn = list(z["residues"])
    exc = int(z["backbone_exclude"])
    _, ca = residue_atoms(PDB, "A", sidechain_only=True)
    assert sorted(ca) == rn, "残基番号が凍結行列と合わない"
    n = len(rn)
    iu = np.triu_indices(n, k=1)
    gap = np.abs(np.subtract.outer(np.array(rn), np.array(rn)))

    Wc = structure_W(rn).copy()
    Wc[gap <= exc] = 0.0
    n_edges = int((Wc[iu] > 0).sum())
    cE = Wc[iu] > 0
    w = W[iu]
    top = np.argsort(-w)[:n_edges]
    non = top[~cE[top]]
    v = w[cE]
    v = v[v > 0]

    print(f"{structure_label():<16} 力場 W の除外 |i−j| <= {exc}"
          f"（凍結行列 {FROZEN.name}, w_sha256 {str(z['w_sha256'])}）")
    print(f"  config の除外 {CFG.backbone_exclude} と一致: {exc == CFG.backbone_exclude}")
    print(f"  密度基準（同じ除外をかけた接触グラフ）{n_edges} 本")
    print(f"  接触グラフの辺でない辺 {len(non)}/{n_edges} = {len(non) / n_edges * 100:.0f}%"
          f" / その配列上の隔たり 中央 {np.median(gap[iu][non]):.0f} 残基")
    print(f"  接触の辺の上での重み: 中央 {np.median(v):.3f}"
          f" / 四分位比 {np.percentile(v, 75) / np.percentile(v, 25):.2f}"
          f" / 最大/中央 {v.max() / np.median(v):.1f} 倍")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
