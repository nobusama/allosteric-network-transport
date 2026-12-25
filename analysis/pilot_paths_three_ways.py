"""パイロット ── PLM-W で ATD 2005 の経路が「細い線」に分かれるか（後半 B の核）。

2026-11-19 実行。**設定は 1 つに固定。振らない。凍結前のパイロット。**

問い（2026-11-08 の整理）:
    構造 W で H372 → I341 の流れを分解すると **375 本に散った**
    （最大 4.53%、上位 5 本で 20.6%、上位 10 本で 36.1%）。
    ATD 2005 の公表経路は 4 位・3.96%。
    つまり構造 W にあるのは「経路」ではなく **伝導する領域**だった。
    → **PLM の W でこの塊が細い線に分かれるか。**

ATD 2005 の設定に合わせる:
    ソース = H372 の 1 残基だけ（ATD は H372 の側鎖だけを 300 K に加熱した）
    ターゲット = I341（公表経路の終点）
    公表経路 = H372 → I327 → F325 → I341（＋ A347, L353）

注意（2026-11-08）: H372 → I341 という向きは **ATD 2005 の都合**であって
グラフ上の根拠はない。実験と照合する向きは α3 → 結合面（`pilot_plmw_controlled.py`）。
こちらは**前半 A（ATD との比較）の予行**であって、実験との照合ではない。

「集中」の判定基準は結果を見る前に決める（§5.6 と同じ扱い）。
本スクリプトは**基準を宣言せずに数字を出すだけ**にしてある。基準の宣言は別途。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from plmatd import attention as attn_mod  # noqa: E402
from plmatd import esmc, graph as g, jacobian as jac, mask as mask_mod  # noqa: E402
from plmatd.config import Config  # noqa: E402
from plmatd.structure import (  # noqa: E402
    contact_W,
    contact_W_sidechain,
    sidechain_atoms,
)
from pdz3_structure_diffusion import residue_atoms, PDB  # noqa: E402

# DEVICE は Jacobian のキャッシュのファイル名に入るので、別の環境で作った
# キャッシュを読めるように環境変数で上書きできる（2026-12-25）。
# 既定は論文の計算を行った環境。モデルも重みも変わらないので数値の規約は変わらない。
MODEL = os.environ.get("PLMATD_MODEL", "esmc-300m")
DEVICE = os.environ.get("PLMATD_DEVICE", "mps")
SOURCE, TARGET = 372, 341
ATD_PATH = [372, 327, 325, 341]  # 公表経路

CFG = Config(
    apc=True, exponent=1.0, backbone_exclude=2, backbone_weight=0.0,
    model=MODEL, mask_metric="cosine", mask_layer=-1,
)

AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def match_density(W: np.ndarray, n_edges: int) -> np.ndarray:
    """上位 `n_edges` 本（上三角）だけ残して密度を揃える（§3.2 の要求）。

    密なグラフは自明に経路が増えるので、経路の「集中」を W 間で比べるには
    辺の本数を揃えないと意味がない。
    """
    W = np.asarray(W, dtype=float).copy()
    iu = np.triu_indices(W.shape[0], k=1)
    vals = W[iu]
    nz = int((vals > 0).sum())
    k = min(n_edges, nz)
    if k <= 0:
        return np.zeros_like(W)
    thr = np.partition(vals, -k)[-k]
    out = np.where(W >= thr, W, 0.0)
    np.fill_diagonal(out, 0.0)
    return np.maximum(out, out.T)


def contains_subsequence(nodes: list[int], want: list[int]) -> bool:
    """`want` が `nodes` の部分列として現れるか（間に別の残基が入ってよい）。"""
    it = iter(nodes)
    return all(any(x == w for x in it) for w in want)



# ---------------------------------------------------------------------------
# 構造 W の作り方（2026-11-20 に切替）
# ---------------------------------------------------------------------------
# 環境変数 PLMATD_STRUCT で振る。既定は新定義の 5.5 Å。
#   "ca"    … 旧定義 Cα 7.8 Å, exp(-d/4)（2026-11-20 以前のすべての結果）
#   "sc5.5" … 側鎖重原子の最短距離 5.5 Å、二値（新定義、既定）
#   "sc6.0" … 同 6.0 Å
# **閾値は GRB2-SH3 で決める。ここで 5.5/6.0 を両方回すのは感度を見るため**
# （PDZ3 の成績で選ぶのではない）。連結性から下限は 5.25 Å（§5.16）。
STRUCT_MODE = os.environ.get("PLMATD_STRUCT", "sc5.5")


def structure_W(rn: list[int], pdb=None, chain: str = "A") -> np.ndarray:
    """構造から W を作る。定義は STRUCT_MODE で決まる。"""
    pdb = pdb or PDB
    if STRUCT_MODE == "ca":
        _, ca = residue_atoms(pdb, chain, sidechain_only=True)
        return contact_W(np.array([ca[r] for r in rn]), cutoff=7.8, decay=4.0)
    if not STRUCT_MODE.startswith("sc"):
        raise ValueError(f"PLMATD_STRUCT が不正: {STRUCT_MODE}")
    cut = float(STRUCT_MODE[2:])
    atoms, _ = sidechain_atoms(pdb, chain)
    return contact_W_sidechain({r: atoms[r] for r in rn}, rn, cutoff=cut, decay=None)


def structure_label() -> str:
    return {"ca": "Cα 7.8Å exp"}.get(STRUCT_MODE, f"側鎖{STRUCT_MODE[2:]}Å 二値")


def pdz3_sequence() -> tuple[str, list[int]]:
    seen: dict[int, str] = {}
    for line in Path(PDB).read_text().splitlines():
        if not line.startswith("ATOM") or line[21] != "A":
            continue
        if line[12:16].strip() != "CA" or line[16] not in (" ", "A"):
            continue
        aa = AA3.get(line[17:20].strip())
        if aa:
            seen[int(line[22:26])] = aa
    nums = sorted(seen)
    return "".join(seen[n] for n in nums), nums


def main() -> int:
    seq, rn = pdz3_sequence()
    idx = {r: i for i, r in enumerate(rn)}
    inv = {i: r for r, i in idx.items()}
    print(f"PDZ3 {len(seq)} 残基 {rn[0]}-{rn[-1]} / config_hash = {CFG.hash()}")
    print(f"ソース {SOURCE} → ターゲット {TARGET}（ATD 2005 と同じ設定）\n")

    backend = esmc.ESMCBackend(MODEL, device=DEVICE)
    Ws: dict[str, np.ndarray] = {}
    jpath = ROOT / "cache/J" / f"{MODEL}_pdz3_1be9A_{DEVICE}.npz"
    with np.load(jpath, allow_pickle=False) as z:
        assert str(z["sequence"]) == seq
        Ws["Jacobian"] = jac.jacobian_to_W(z["J"].astype(np.float32), CFG)
    Ws["attention"] = attn_mod.attention_to_W(backend.attention(seq), CFG)
    Ws["W^mask"] = mask_mod.mask_to_W(backend, seq, CFG, batch_size=20)
    prot, ca = residue_atoms(PDB, "A", sidechain_only=True)
    Ws["構造(参照)"] = structure_W(rn)
    print(f"構造 W の定義: {structure_label()}")

    si, ti = idx[SOURCE], idx[TARGET]
    # 密度の基準は構造 W の辺数（これが物理的に意味のある疎さ）
    iu = np.triu_indices(len(rn), k=1)
    n_edges = int((Ws["構造(参照)"][iu] > 0).sum())
    print(f"密度を揃える: 上三角の辺を上位 {n_edges} 本に統一（構造 W の辺数）")
    for k in list(Ws):
        before = int((Ws[k][iu] > 0).sum())
        Ws[k] = match_density(Ws[k], n_edges)
        after = int((Ws[k][iu] > 0).sum())
        print(f"  {k:<14} {before:>6} → {after:>6} 本")
    print()

    rows = []
    for wname, W in Ws.items():
        P = g.pinv_laplacian(g.laplacian(W))
        phi = g.potential(P, si, sink=ti)
        F = g.edge_currents(W, phi)
        paths = g.decompose_flow(F, phi, si, ti, min_fraction=1e-4, max_paths=2000)
        total = sum(p.flow for p in paths)
        if total <= 0:
            print(f"{wname}: 流れが出ません")
            continue
        frac = np.array([p.flow / total for p in paths])
        cum = np.cumsum(frac)

        # ATD の公表経路が何位にいるか（ノード列が完全一致するもの）
        # ATD の公表経路は**部分列**として照合する（間に別の残基が入ってよい）。
        # 完全一致で探すと、同じ中継を通る経路を取りこぼす。
        atd_nodes = [idx[r] for r in ATD_PATH]
        atd_rank = next(
            (k + 1 for k, p in enumerate(paths)
             if contains_subsequence(list(p.nodes), atd_nodes)), None
        )
        rows.append(
            dict(
                W=wname, n=len(paths), top1=frac[0],
                top5=cum[min(4, len(cum) - 1)], top10=cum[min(9, len(cum) - 1)],
                n50=int(np.searchsorted(cum, 0.5) + 1),
                atd_rank=atd_rank,
                atd_frac=frac[atd_rank - 1] if atd_rank else None,
                R=float(g.effective_resistance(P, si, ti))
                if hasattr(g, "effective_resistance") else float("nan"),
                paths=paths, frac=frac,
            )
        )

    print(f"{'W':<14}{'経路数':>7}{'最大':>8}{'上位5':>8}{'上位10':>8}"
          f"{'50%に必要':>11}{'ATDの順位':>11}")
    for r in rows:
        ar = f"{r['atd_rank']} ({r['atd_frac']:.1%})" if r["atd_rank"] else "圏外"
        print(f"{r['W']:<14}{r['n']:>7}{r['top1']:>8.1%}{r['top5']:>8.1%}"
              f"{r['top10']:>8.1%}{r['n50']:>11}{ar:>11}")

    print("\n--- 上位 5 本の中身（残基番号） ---")
    for r in rows:
        print(f"\n[{r['W']}]  経路 {r['n']} 本")
        for k, p in enumerate(r["paths"][:5]):
            seqs = " → ".join(str(inv[i]) for i in p.nodes)
            print(f"  {k + 1}. {r['frac'][k]:>6.2%}  {seqs}")
        if r["atd_rank"]:
            pth = r["paths"][r["atd_rank"] - 1]
            print(f"  → ATD 2005 の中継を含む最上位は {r['atd_rank']} 位 "
                  f"({r['atd_frac']:.2%}): " + " → ".join(str(inv[i]) for i in pth.nodes))

    print("\n" + "=" * 74)
    print("【注意】2026-11-19 のパイロット。設定 1 つ、振っていない。")
    print("「集中」の合格基準はまだ宣言していない。宣言は結果を見る前に行う必要があるため、")
    print("この数字を見た事実を記録した上で、基準は SH3 で決める。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
