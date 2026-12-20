"""B2a の経験分布がどれだけ離散的かを数える（2026-11-23、外部査読の確認）。

**なぜ必要か** ── 本文は「本物 +0.87 に対し B2a は +0.83 ± 0.09、片側 p = 0.582」と
書いていた。正規分布を仮定すると上側確率は約 0.33 になるはずで、0.58 と合わない。
**同順位を含む経験的 p 値の計算方法を明示する必要がある**。

5 残基・1 組の同順位の Spearman は十数通りの値しか取らないので、ヌル分布は
連続ではなく**少数の値に積み上がる**。したがって (i) 平均 ± SD から p は復元できず、
(ii) 「以上」で数えるか「より大きい」で数えるかで p が大きく変わる。

この実行は両方を数えて差を出す。力場エネルギー W の側は `pilot_b2a_ties_energy.py`。
"""
import sys, collections
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/"analysis"))
from plmatd import jacobian as jac, nulls
from pilot_ladder_matched import excl
from pilot_paths_three_ways import CFG, DEVICE, MODEL, match_density, pdz3_sequence, structure_W
from pilot_b2_rewire import readout
from pilot_time_evolution import SOURCE

seq, rn = pdz3_sequence(); idx = {r: i for i, r in enumerate(rn)}; si = idx[SOURCE]
with np.load(ROOT/"cache/J"/f"{MODEL}_pdz3_1be9A_{DEVICE}.npz") as z:
    Wj = jac.jacobian_to_W(z["J"].astype(np.float32), CFG)
Wc = excl(structure_W(rn), rn, CFG.backbone_exclude)
ne = int((Wc[np.triu_indices(len(rn), 1)] > 0).sum())
Wj = match_density(Wj, ne)

rho0 = readout(Wj, si, idx)[0]
rng = np.random.default_rng(20261123)
vals = np.array([readout(nulls.shuffle_edge_weights(Wj, rng), si, idx)[0] for _ in range(200)])
print(f"observed rho = {rho0:+.4f}   edges = {ne}")
print("B2a 200 draws:", f"mean {vals.mean():+.3f}  sd {vals.std():.3f}")
c = collections.Counter(np.round(vals, 4))
print("distinct values:", len(c))
for v, k in sorted(c.items(), key=lambda x: -x[0]):
    print(f"   rho = {v:+.4f}   {k:3d} draws")
ge = int((vals >= rho0 - 1e-12).sum()); gt = int((vals > rho0 + 1e-12).sum())
eq = int(np.isclose(vals, rho0).sum())
print(f"\n>= observed : {ge}   > observed : {gt}   == observed : {eq}")
print(f"p (>=, +1 correction) = {(1+ge)/(1+200):.3f}")
print(f"p (>,  +1 correction) = {(1+gt)/(1+200):.3f}")
print(f"p (ties counted half) = {(1+gt+eq/2)/(1+200):.3f}")
