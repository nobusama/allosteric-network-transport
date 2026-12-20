"""流れの分解を感度格子に通す（2026-11-21、§5.14 の引き直し）。

**なぜ必要か**

§5.14（2026-11-08）は「H372 → I341 の流れを分けると **375 本**に散り、最大 4.53%、
**ATD 2005 の公表経路は 4 位・3.96%**」と報告し、1 本目の 4 節の見出し級の数値になっている。
ところがこれは

1. **旧い Cα 7.8 Å の指数減衰の構造 W** で測った値である（側鎖定義への切替は 2026-11-20、§5.17）。
   §5.17 は「経路分解とネットワーク図は全部再計算が要る」と書いたが、**この数値は引き直していない**。
2. **「375 本」は打ち切りの産物**である。`decompose_flow(min_fraction=...)` を
   1e-4 / 1e-5 / 1e-6 / 0 と動かすと **149 / 187 / 226 / 375 本**になり、
   最大・上位 5・上位 10・ATD の順位は**どれも動かない**。
   つまり経路の本数はグラフの性質ではなく**どこで数えるのをやめたかの性質**である。

**この実行ですること**

(a) 上の min_fraction 依存を旧 Cα 定義で再現して記録に残す。
(b) 凍結した側鎖定義で、**感度格子 5 点 × 除外 0/2 × W 3 本**の流れの分解を測る。
    除外と密度の扱いは §5.38 に揃える（密度はその条件の構造 W の辺数）。

**宣言（計算の前に書く。結果を見て書き換えない）**

* 報告する量は **(i) 最大の 1 本が占める割合、(ii) 流れの 50% に要る本数、
  (iii) ATD の公表経路の順位と占有率**。
  **経路の総数は報告しない**（上の (2) の理由で、打ち切りの関数だから）。
* **格子をまたいで一貫する量だけを主結果にする。**
  ATD の公表経路の順位が格子で大きく動くなら、**「4 位」という数値は本文から外す**。
* 「経路は解像しない」という §2 の結論は (i)(ii) で判定する ──
  最大の 1 本が過半を占める条件が 1 つもなければ、結論は格子に対して頑健である。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from plmatd import esmc, graph as g, jacobian as jac, mask as mask_mod  # noqa: E402
from plmatd.structure import contact_W, contact_W_sidechain, sidechain_atoms  # noqa: E402
from pdz3_structure_diffusion import PDB, residue_atoms  # noqa: E402
from pilot_ladder_matched import excl  # noqa: E402
from pilot_paths_three_ways import (  # noqa: E402
    ATD_PATH, CFG, DEVICE, MODEL, SOURCE, TARGET,
    contains_subsequence, match_density, pdz3_sequence,
)

CUTS = (5.5, 5.75, 6.0, 6.5, 7.0)
EXCLUDES = (0, 2)
MIN_FRACTION = 1e-4      # 以後この 1 つに固定する（本数は報告しないので影響しない）


def decompose(W: np.ndarray, si: int, ti: int, rn: list[int],
              min_fraction: float = MIN_FRACTION, max_paths: int = 2000):
    """(経路数, 占有率の配列, 50% に要る本数, ATD 経路の順位, その占有率)。"""
    P = g.pinv_laplacian(g.laplacian(W))
    phi = g.potential(P, si, sink=ti)
    F = g.edge_currents(W, phi)
    paths = g.decompose_flow(F, phi, si, ti,
                             min_fraction=min_fraction, max_paths=max_paths)
    if not paths:
        return None
    fr = np.array([p.flow for p in paths], dtype=float)
    # 分母は注入電流（2026-12-13、外部査読）。以前は抽出した経路流量の和で割っており、
    # 打ち切りの残り（0.04〜0.21%）の分だけ割合が高めに出ていた。
    fr = fr / float(F[si, :].sum())
    hit = [k for k, p in enumerate(paths)
           if contains_subsequence([rn[i] for i in p.nodes], ATD_PATH)]
    n50 = int(np.searchsorted(np.cumsum(fr), 0.5) + 1)
    return (len(paths), fr, n50,
            (hit[0] + 1 if hit else None), (fr[hit[0]] if hit else None))


def main() -> int:
    print(__doc__)
    print("=" * 104)
    t0 = time.time()
    seq, rn = pdz3_sequence()
    idx = {r: i for i, r in enumerate(rn)}
    si, ti = idx[SOURCE], idx[TARGET]
    atoms, _ = sidechain_atoms(PDB, "A")
    A = {r: atoms[r] for r in rn}
    _, ca = residue_atoms(PDB, "A", sidechain_only=True)
    X = np.array([ca[r] for r in rn])

    backend = esmc.ESMCBackend(MODEL, device=DEVICE)
    with np.load(ROOT / "cache/J" / f"{MODEL}_pdz3_1be9A_{DEVICE}.npz",
                 allow_pickle=False) as z:
        assert str(z["sequence"]) == seq
        WJ = jac.jacobian_to_W(z["J"].astype(np.float32), CFG)
    WM = mask_mod.mask_to_W(backend, seq, CFG, batch_size=20)

    # ---- (a) 「375 本」の出どころ（旧 Cα 7.8 Å 指数減衰）----
    print("### (a) 経路の本数は打ち切りの関数である（旧 Cα 7.8 Å 指数減衰、§5.14 の設定）")
    Wca = contact_W(X, cutoff=7.8, decay=4.0)
    print(f"    {'min_fraction':>14}{'経路数':>8}{'最大':>8}{'上位5':>8}{'上位10':>8}"
          f"{'ATD 順位':>10}{'ATD 占有':>10}")
    for mf, mp in ((1e-4, 2000), (1e-5, 2000), (1e-6, 5000), (0.0, 5000)):
        r = decompose(Wca, si, ti, rn, min_fraction=mf, max_paths=mp)
        npth, fr, n50, rk, sh = r
        print(f"    {mf:>14.0e}{npth:>8}{fr[0] * 100:>7.2f}%{fr[:5].sum() * 100:>7.1f}%"
              f"{fr[:10].sum() * 100:>7.1f}%{(rk or 0):>10}{(sh or 0) * 100:>9.2f}%")
    print("    → **本数だけが動き、占有率と ATD の順位は動かない。**"
          " §5.14 の「375 本」は min_fraction = 0 の値である\n")

    # ---- (b) 凍結した側鎖定義で格子を回す ----
    print("### (b) 凍結した側鎖定義の感度格子（除外と密度は §5.38 に揃える）")
    print(f"    min_fraction は {MIN_FRACTION:.0e} に固定。**経路の総数は報告しない**\n")
    hdr = (f"{'閾値':>7}{'除外':>5}{'辺':>6}  "
           + "".join(f"{w:^34}" for w in ("構造 W", "Jacobian", "W^mask")))
    print(hdr)
    print(f"{'':>18}  " + "".join(f"{'最大 / 50%に要る本数 / ATD の順位':^34}" for _ in range(3)))
    print("  " + "-" * (len(hdr) + 6))
    keep: dict[tuple[float, int, str], tuple] = {}
    for cut in CUTS:
        Wc0 = contact_W_sidechain(A, rn, cutoff=cut, decay=None)
        for k in EXCLUDES:
            Wc = excl(Wc0, rn, k)
            n_edges = int((np.triu(Wc) > 0).sum())
            cells = []
            for name, W in (("構造 W", Wc),
                            ("Jacobian", excl(WJ, rn, k) if k else WJ),
                            ("W^mask", excl(WM, rn, k) if k else WM)):
                r = decompose(match_density(W, n_edges), si, ti, rn)
                if r is None:
                    cells.append("流れが分解できない")
                    continue
                npth, fr, n50, rk, sh = r
                keep[(cut, k, name)] = (fr, n50, rk, sh)
                atd = f"{rk:>3}位 {sh * 100:5.2f}%" if rk else "  現れない  "
                cells.append(f"{fr[0] * 100:5.2f}% {n50:>3}本 {atd}")
            print(f"{cut:>7}{k:>5}{n_edges:>6}  " + "".join(f"{c:^34}" for c in cells))

    # ---- 判定 ----
    print("\n### 宣言した判定に照らす")
    mx = [v[0][0] for v in keep.values()]
    n50s = [v[1] for v in keep.values()]
    print(f"    (i) 最大の 1 本の占有率: {min(mx) * 100:.2f}〜{max(mx) * 100:.2f}%"
          f"（全 {len(mx)} セル）── 過半を占めるセルは "
          f"{sum(1 for x in mx if x > 0.5)} 個")
    print(f"    (ii) 流れの 50% に要る本数: {min(n50s)}〜{max(n50s)} 本")
    sr = [v[2] for kk, v in keep.items() if kk[2] == "構造 W"]
    jr = [v[2] for kk, v in keep.items() if kk[2] == "Jacobian"]
    print(f"    (iii) ATD の公表経路の順位 ── 構造 W: {sr}")
    print(f"                                  Jacobian: "
          f"{[x if x else '現れない' for x in jr]}")
    print("\n【読み方】(i)(ii) が格子に対して頑健なら「経路は解像しない」は主結果にできる。")
    print("(iii) が格子で大きく動くなら、ATD の公表経路の順位は本文から外す（宣言どおり）。")
    print(f"所要 {time.time() - t0:.0f} 秒")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
