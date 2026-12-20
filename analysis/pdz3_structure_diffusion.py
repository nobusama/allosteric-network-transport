"""PDZ3（1BE9）の構造 W 上で拡散を解き、ATD 2005 の経路と照合する。

装置の検証の予行演習。**PLM は使わない。**
構造の接触から W を作り、L⁺ の読み出し（φ, I_m, F_ij, 経路分解）が
ATD 2005 の公表済み経路をどこまで再現するかを見る。

ATD 2005（Ota & Agard, JMB 351:345-354）の経路:
    H372（加熱） → I327 → F325 → I341   （＋ A347, L353）

注意（§5.8 の結論）: 「20 年前の予測が当たった」とは書けない。
前半（H372 → I327 → F325）は結合面なので実測とよく合うが、
遠い側は A347 以外、距離から期待される以上のシグナルがない。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from plmatd import graph as g  # noqa: E402
from plmatd.structure import contact_W  # noqa: E402

PDB = Path(__file__).resolve().parent.parent / "data/pdb/1be9.pdb"

# ATD 2005 の経路残基（PDB 番号）
ATD_PATH = {372: "H372 (加熱)", 327: "I327", 325: "F325", 341: "I341"}
ATD_EXTRA = {347: "A347", 353: "L353"}

BACKBONE = {"N", "CA", "C", "O", "OXT"}


def residue_atoms(path: Path, chain: str, sidechain_only: bool = True):
    """残基番号 → 重原子座標のリスト。Gly など側鎖が無い場合は CA を使う。"""
    heavy: dict[int, list] = {}
    ca: dict[int, list] = {}
    for line in path.read_text().splitlines():
        if not line.startswith(("ATOM", "HETATM")) or line[16] not in (" ", "A"):
            continue
        if line[21] != chain:
            continue
        elem = line[76:78].strip()
        name = line[12:16].strip()
        if elem == "H" or name.startswith("H"):
            continue
        rn = int(line[22:26])
        xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        if name == "CA":
            ca[rn] = xyz
        if sidechain_only and name in BACKBONE:
            continue
        heavy.setdefault(rn, []).append(xyz)
    for rn, c in ca.items():
        heavy.setdefault(rn, [c])
    return heavy, ca


def main() -> None:
    # ---------------- 構造の読込 ----------------
    prot, prot_ca = residue_atoms(PDB, "A", sidechain_only=True)
    lig, _ = residue_atoms(PDB, "B", sidechain_only=False)
    resnums = sorted(prot_ca)
    idx = {r: i for i, r in enumerate(resnums)}
    n = len(resnums)
    coords = np.array([np.mean(prot[r], axis=0) for r in resnums])
    ca_coords = np.array([prot_ca[r] for r in resnums])
    print(f"PDZ3 (1BE9 鎖A): {n} 残基  {resnums[0]}-{resnums[-1]}")

    # ---------------- 結合面 S（Faure 2022 の定義、§5.1） ----------------
    lig_xyz = np.array([a for atoms in lig.values() for a in atoms])
    site = []
    for r in resnums:
        d = np.linalg.norm(np.array(prot[r])[:, None, :] - lig_xyz[None, :, :], axis=-1)
        if d.min() < 5.0:
            site.append(r)
    print(f"結合面 S (リガンドから 5 Å 以内): {len(site)} 残基  {site}")

    # リガンドまでの距離（ナルモデル B0）
    dist = np.array(
        [
            np.linalg.norm(
                np.array(prot[r])[:, None, :] - lig_xyz[None, :, :], axis=-1
            ).min()
            for r in resnums
        ]
    )

    # ---------------- 構造 W ----------------
    W = contact_W(ca_coords, cutoff=7.8, decay=4.0)  # Erman 2026 と同系の重み
    L = g.laplacian(W)
    print(f"W: 非零エッジ {int((W > 0).sum() // 2)}  連結成分 {g.n_components(L)}")
    P = g.pinv_laplacian(L)

    def report(score: np.ndarray, title: str, exclude: list[int]) -> None:
        """ATD の残基が全体で何位に来るかを表示する。"""
        ex = {idx[r] for r in exclude}
        for r in resnums:  # 配列上の隣接も外す（§5.1）
            if any(abs(r - e) <= 1 for e in exclude):
                ex.add(idx[r])
        keep = np.array([i for i in range(n) if i not in ex])
        order = keep[np.argsort(-score[keep])]
        rank = {resnums[i]: k + 1 for k, i in enumerate(order)}
        print(f"\n{title}  (評価対象 {len(keep)} 残基)")
        print("  上位10:", ", ".join(f"{resnums[i]}" for i in order[:10]))
        for r, label in {**ATD_PATH, **ATD_EXTRA}.items():
            if r in rank:
                pct = 100 * rank[r] / len(keep)
                mark = " ★" if pct <= 20 else ""
                print(
                    f"  {label:12s} 順位 {rank[r]:3d}/{len(keep)} "
                    f"(上位 {pct:4.1f}%)  距離 {dist[idx[r]]:5.1f} Å{mark}"
                )
            else:
                print(f"  {label:12s} ── 評価対象外（ソース近傍）")

    # ============ (a) 結合面全体を加熱（§5.8 の「集合 S」） ============
    phi_site = g.potential(P, [idx[r] for r in site], sink=None)
    F_site = g.edge_currents(W, phi_site)
    I_site = g.node_currents(F_site)
    report(phi_site, "【a-1】φ  ソース = 結合面全体（近さ）", site)
    report(I_site, "【a-2】I_m ソース = 結合面全体（経路上にいること）", site)

    # ============ (b) H372 だけを加熱（ATD 2005 と同じ） ============
    phi_h = g.potential(P, idx[372], sink=None)
    I_h = g.node_currents(g.edge_currents(W, phi_h))
    report(I_h, "【b】I_m ソース = H372 のみ（ATD 2005 と同じ入口）", [372])

    # ============ (c) 経路分解：H372 → I341 ============
    phi_st = g.potential(P, idx[372], sink=idx[341])
    F_st = g.edge_currents(W, phi_st)
    paths = g.decompose_flow(F_st, phi_st, idx[372], idx[341], min_fraction=0.01)
    total = sum(p.flow for p in paths)
    print(f"\n【c】経路分解  H372 → I341   ({len(paths)} 本, 合計 {total:.3f})")
    for k, p in enumerate(paths[:6], 1):
        seq = " → ".join(str(resnums[i]) for i in p.nodes)
        hit = [resnums[i] for i in p.nodes if resnums[i] in (327, 325)]
        mark = f"  ← ATD の {hit} を通る" if hit else ""
        print(f"  {k}. {p.flow / total * 100:5.1f}%  {seq}{mark}")

    # 有効抵抗
    print(
        f"\n有効抵抗 R(H372, I341) = "
        f"{g.effective_resistance(P, idx[372], idx[341]):.3f}"
    )

    # ============ (d) 距離との比較（ナルモデル B0） ============
    from scipy import stats

    ex = {idx[r] for r in site}
    keep = np.array([i for i in range(n) if i not in ex])
    r_phi = stats.spearmanr(phi_site[keep], -dist[keep])
    r_Im = stats.spearmanr(I_site[keep], -dist[keep])
    print("\n【d】ナルモデル B0（距離）との関係 ── 結合面外 "
          f"{len(keep)} 残基")
    print(f"  φ   vs -距離 : Spearman {r_phi.statistic:+.3f}")
    print(f"  I_m vs -距離 : Spearman {r_Im.statistic:+.3f}")
    print("  → 距離との相関が高いほど「近いから効くだけ」に近い。")
    print("     PLM-W でこれを下げられるかが §5.3 の主張の形。")


if __name__ == "__main__":
    main()
