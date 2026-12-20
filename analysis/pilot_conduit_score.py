"""パイロット ── 経路を「ソースに依存する超過分」として定義する（2026-11-19）。

**なぜ定義を変えるか**

`pilot_cold_bath.py` の結果:
  * 冷浴の `I_m` で上位に来る残基は**高次数のハブ**だった（375/388/379 が次数順位 3/4/7）
  * 全ターゲット走査の中継頻度でも、経路外の対照 Y392 が ATD の経路残基より上に来た
  * I327 自身が次数 2 位なので、「I327 が 4 位」もきれいな証拠にならない

→ **「流れが多い残基」では経路を定義できない。** 次数と距離で説明されてしまう。

**新しい定義（2026-11-19、user との議論）── 2 つの条件を課す**

条件 1: **共変量で説明できない超過分であること**（残基ごとの残差。別スクリプトで評価）
条件 2: **ソースに依存すること**（これが本スクリプト）

条件 2 の論理: **次数はソースに依存しない。** ハブはどこから流しても光る。
しかし導管なら、関係のあるソースのときだけ光るはず。だから

    導管スコア(m) = I_m(本来のソース) − ⟨I_m(単一残基ソース)⟩_全残基平均

引く側は「ハブらしさ」の場そのもの。**ハブは差がゼロになり、導管だけが残る。**

**ソースの選び方**: 実際に起きている摂動はリガンド結合なので、ソースは**結合面**。
α3 をソースにしていたのは妥協だった（Lehner の Binding が測っているのは結合の摂動）。
シンクは指定しない（冷浴、§4.3）。ATD と同じく、熱は 1 点に消えず全体に抜ける。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from plmatd import attention as attn_mod  # noqa: E402
from plmatd import esmc, graph as g, jacobian as jac, mask as mask_mod  # noqa: E402
from plmatd.structure import contact_W  # noqa: E402
from pdz3_structure_diffusion import residue_atoms, PDB  # noqa: E402
from pilot_paths_three_ways import CFG, DEVICE, MODEL, match_density, pdz3_sequence, structure_W, structure_label  # noqa: E402

ALPHA3 = list(range(394, 403))
ATD_RES = [327, 325, 341, 347, 353]
OFF_PATH = 392


def hubness_field(W: np.ndarray, P: np.ndarray) -> np.ndarray:
    """⟨I_m⟩ を全単一残基ソースで平均した場。ソースに依存しない「ハブらしさ」。"""
    n = W.shape[0]
    acc = np.zeros(n)
    for s in range(n):
        phi = g.potential(P, s, sink=None)
        acc += g.node_currents(g.edge_currents(W, phi))
    return acc / n


def main() -> int:
    print(__doc__)
    print("=" * 80)

    seq, rn = pdz3_sequence()
    idx = {r: i for i, r in enumerate(rn)}
    n = len(rn)

    backend = esmc.ESMCBackend(MODEL, device=DEVICE)
    Ws: dict[str, np.ndarray] = {}
    with np.load(
        ROOT / "cache/J" / f"{MODEL}_pdz3_1be9A_{DEVICE}.npz", allow_pickle=False
    ) as z:
        assert str(z["sequence"]) == seq
        Ws["Jacobian"] = jac.jacobian_to_W(z["J"].astype(np.float32), CFG)
    Ws["attention"] = attn_mod.attention_to_W(backend.attention(seq), CFG)
    Ws["W^mask"] = mask_mod.mask_to_W(backend, seq, CFG, batch_size=20)
    prot, ca = residue_atoms(PDB, "A", sidechain_only=True)
    X = np.array([ca[r] for r in rn])
    lig, _ = residue_atoms(PDB, "B", sidechain_only=False)
    lx = np.array([a for v in lig.values() for a in v])
    dist_lig = np.array(
        [np.linalg.norm(np.array(prot[r])[:, None, :] - lx[None, :, :], axis=-1).min()
         for r in rn]
    )
    Ws["構造(参照)"] = structure_W(rn)
    iu = np.triu_indices(n, k=1)
    n_edges = int((Ws["構造(参照)"][iu] > 0).sum())
    for k in list(Ws):
        Ws[k] = match_density(Ws[k], n_edges)

    face = [r for r in rn if dist_lig[idx[r]] < 5.0]
    a3 = [r for r in ALPHA3 if r in idx]
    print(f"PDZ3 {n} 残基 / 密度を揃えた（上三角 {n_edges} 本）/ config {CFG.hash()}")
    print(f"ソース = 結合面 {len(face)} 残基 {face}")
    print(f"対照のソース = α3 {len(a3)} 残基\n")

    for wname, W in Ws.items():
        P = g.pinv_laplacian(g.laplacian(W))
        deg = W.sum(1)
        hub = hubness_field(W, P)

        print("=" * 80)
        print(f"### {wname}")
        print("=" * 80)
        print(f"  ハブらしさの場 ⟨I_m⟩ と次数の Spearman: "
              f"{spearmanr(hub, deg).statistic:+.3f}  "
              f"（1 に近ければ『⟨I_m⟩ はほぼ次数』＝引く対象として妥当）")

        rows = {}
        for sname, src in (("結合面", face), ("α3", a3)):
            phi = g.potential(P, [idx[r] for r in src], sink=None)
            I = g.node_currents(g.edge_currents(W, phi))
            # 導管スコア：ハブらしさを引く。尺度を合わせてから引く
            cond = I / (I.sum() or 1) - hub / (hub.sum() or 1)
            rows[sname] = (I, cond)
            ex = set(src)
            # ソース自身は除いて順位をつける
            mask = np.array([r not in ex for r in rn])
            for lab, s in (("生 I_m", I), ("導管スコア", cond)):
                sv = np.where(mask, s, -np.inf)
                top = np.argsort(-sv)[:8]
                tag = "  ".join(
                    f"{'★' if rn[i] in ATD_RES else '○' if rn[i] == OFF_PATH else ''}{rn[i]}"
                    for i in top
                )
                rho_d = spearmanr(s[mask], deg[mask]).statistic
                print(f"  {sname:<5}{lab:<12} 上位8: {tag}")
                print(f"  {'':<5}{'':<12} 次数との Spearman {rho_d:+.3f}")
        # ソースを変えたときの入れ替わり
        c1, c2 = rows["結合面"][1], rows["α3"][1]
        print(f"  結合面ソース と α3 ソース の導管スコアの Spearman: "
              f"{spearmanr(c1, c2).statistic:+.3f}")
        print(f"  （生 I_m 同士は {spearmanr(rows['結合面'][0], rows['α3'][0]).statistic:+.3f}。"
              f"生の方が高ければ、生はソースに依らない成分＝ハブを測っている）")
        print()

    print("=" * 80)
    print("【注意】2026-11-19 のパイロット。設定 1 つ、振っていない。")
    print("★ = ATD 2005 の経路残基、○ = 経路外の対照 Y392。ATD との一致は判定基準ではない。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
