"""パイロット ── 残基番号を確定させ、Stock らの接触クラスターを標的にする（2026-11-20）。

**出典** Ali, Gulzar, Wolf, Stock, arXiv:2209.07829（PDZ3 の非平衡 MD、100 本 × 1 µs）。
Table S1 の Leiden クラスター 1 が「アロステリック遷移を媒介する 11 本の相関接触」:

    r102,(−3)  r28,102  r39,102  r28,101  r97,102  r101,(−4)
    r101,(−3)  r94,102  r103,(−4)  r55,102  r103,(−3)

負の番号はリガンド（−4 … 0）。**タンパク質どうしは 6 本**で、すべて 101 か 102 に接続する。
クラスター 2 は「Phe100 と β2–β3 ループ」を結ぶ 9 本で、第 2 の標的にする。

**番号の問題（これを先に片づける）**

* ATD 2005 は「位置 29 = F325」なので **offset 296**
* Hamm 2021 本文の **Tyr397**（PSD-95 全長番号）＝ Stock の **Tyr97**（ドメイン番号）なので **offset 300**
* **両者は 4 ずれている。**同じ offset で読むと全部外れる

ここでは**構造で決める**。Table S1 の全クラスターからタンパク質どうしのペアを集め、
offset を振って「1BE9 で実際に接触しているペアの割合」が最大になる offset を選ぶ。
接触の定義は Stock に合わせて**側鎖を含む重原子の最短距離 < 4.5 Å**（本文 p.3）。

**標的化の設計**

ソース = α3、シンク = 結合面。クラスター 1 の 6 本はすべて α3 の端（101/102 → 401/402）に
接続するので、**「α3 に接する辺の中で上位に来るか」**という形でしか問えない（ソース直結は自明）。
これは自明ではない問い ── α3 に接する残基は多く、Stock はそのうち特定の組だけが
相関クラスターを作ると言っている。
残基の側では、クラスター 1 のうち **α3 の外にあるのは 3 残基だけ**なので、
クラスター 1* と 2 も合わせた集合で測る。
B8 ナルモデルを全行に並べる（2026-11-19 の決定）。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from plmatd import attention as attn_mod  # noqa: E402
from plmatd import esmc, graph as g, jacobian as jac, mask as mask_mod  # noqa: E402
from plmatd.structure import contact_W  # noqa: E402
from pdz3_structure_diffusion import residue_atoms, PDB  # noqa: E402
from pilot_attention_artifact import seq_gap_profile_W  # noqa: E402
from pilot_conduit_score import hubness_field  # noqa: E402
from pilot_paths_three_ways import CFG, DEVICE, MODEL, match_density, pdz3_sequence, structure_W, structure_label  # noqa: E402

ALPHA3 = list(range(394, 403))
STOCK_CUT = 4.5  # Stock の接触の定義（重原子の最短距離）

# Table S1（arXiv:2209.07829）をそのまま写したもの。負はリガンド。
CLUSTERS: dict[str, str] = {
    "1": "r102,(−3) r28,102 r39,102 r28,101 r97,102 r101,(−4) r101,(−3) r94,102 "
         "r103,(−4) r55,102 r103,(−3)",
    "1*": "r32,70 r32,71 r32,69 r55,97 r98,102 r5,95 r29,34 r94,98 r95,99 r93,97 r39,97",
    "2": "r29,100 r37,100 r35,100 r30,100 r28,100 r97,100 r34,100 r31,100 r96,100",
    "2*": "r97,101 r96,99 r100,103 r99,102",
    "3": "r35,69 r35,68 r33,69 r34,69 r35,67 r33,70 r34,68 r58,68 r33,71 r35,70 r59,68 "
         "r33,68 r29,71 r36,79",
    "3*": "r34,70 r60,68 r61,68 r60,67 r28,72 r27,72 r67,78 r62,86 r36,75 r59,79 r73,(−2) "
          "r76,(−1) r30,72 r36,71 r36,70 r79,86 r70,74 r69,74 r34,96 r66,70 r28,38 r42,(−1) "
          "r30,34 r28,35 r31,73 r30,36 r30,70 r30,35 r67,79",
    "4": "r28,(−4) r27,(−3) r29,(−4) r27,(−4) r28,(−3) r72,(−4)",
    "4*": "r72,(−2) r27,(−2) r76,(−2) r72,(−3) r31,(−4) r39,(−3)",
    "5": "r78,82 r62,82 r82,86 r79,82 r63,82 r81,86 r77,81 r79,83 r18,81 r83,86",
    "5*": "r63,81 r82,85 r80,83 r62,78 r63,78 r59,62",
    "6": "r21,25 r20,(−1) r18,(0) r21,43 r21,(−1) r21,45 r21,24 r24,(0) r22,(−1) r18,(−1) "
         "r21,42 r18,82 r21,46 r18,83 r18,86",
}


def parse_pairs(s: str) -> list[tuple[int, int]]:
    """'r28,102' → (28, 102)。リガンド側（括弧つきの負）は捨てる。"""
    out = []
    for tok in re.findall(r"r(\(?[−-]?\d+\)?),\s*(\(?[−-]?\d+\)?)", s):
        try:
            a, b = (int(x.replace("(", "").replace(")", "").replace("−", "-")) for x in tok)
        except ValueError:
            continue
        if a > 0 and b > 0:
            out.append((min(a, b), max(a, b)))
    return out


def heavy_min_dist(path, chain: str) -> tuple[dict[int, np.ndarray], list[int]]:
    """重原子（水素以外）の座標を残基ごとに集める。主鎖も含む（Stock の定義）。"""
    acc: dict[int, list[list[float]]] = {}
    for line in Path(path).read_text().splitlines():
        if not line.startswith("ATOM") or line[16] not in (" ", "A") or line[21] != chain:
            continue
        name = line[12:16].strip()
        if name.startswith("H") or line[76:78].strip() == "H":
            continue
        acc.setdefault(int(line[22:26]), []).append(
            [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        )
    rns = sorted(acc)
    return {r: np.array(acc[r]) for r in rns}, rns


def rank_of(score: np.ndarray, pick: np.ndarray) -> np.ndarray:
    """降順の順位（1 が最大）。"""
    order = np.argsort(np.argsort(-score)) + 1
    return order[pick]


def main() -> int:
    print(__doc__)
    print("=" * 88)

    seq, rn = pdz3_sequence()
    idx = {r: i for i, r in enumerate(rn)}
    n = len(rn)
    heavy, hrn = heavy_min_dist(PDB, "A")

    # ---------------- 番号の確定 ----------------
    print("### (0) 番号の確定 ── Table S1 の全ペアが 1BE9 で接触するかで offset を決める")
    print("=" * 88)
    allp = sorted({p for s in CLUSTERS.values() for p in parse_pairs(s)})
    print(f"Table S1 のタンパク質どうしのペア {len(allp)} 本を使う（リガンド側は除外）\n")

    def hit_rate(off: int) -> tuple[float, int, int]:
        ok = tot = 0
        for a, b in allp:
            ra, rb = a + off, b + off
            if ra in heavy and rb in heavy:
                tot += 1
                d = np.linalg.norm(
                    heavy[ra][:, None, :] - heavy[rb][None, :, :], axis=-1
                ).min()
                ok += int(d < STOCK_CUT)
        return (ok / tot if tot else 0.0), ok, tot

    scan = [(hit_rate(o), o) for o in range(280, 320)]
    scan.sort(reverse=True)
    print(f"{'offset':>8}{'接触している割合':>18}{'本数':>12}")
    for (rate, ok, tot), o in scan[:5]:
        print(f"{o:>8}{rate:>18.3f}{f'{ok}/{tot}':>12}")
    OFF = scan[0][1]
    print(f"\n→ **offset = {OFF}**（Stock/Hamm のドメイン番号 + {OFF} = 1BE9 の残基番号）")
    print(f"   ATD 2005 の offset は 296 なので **4 ずれている**。混同すると全部外れる。")
    print(f"   検算: 97→{97+OFF}{seq[idx[97+OFF]]}（Hamm の Tyr397）、"
          f"100→{100+OFF}{seq[idx[100+OFF]]}、55→{55+OFF}{seq[idx[55+OFF]]}、"
          f"102→{102+OFF}（α3 の末端）\n")

    def to_res(p: int) -> int | None:
        r = p + OFF
        return r if r in idx else None

    c1 = [(to_res(a), to_res(b)) for a, b in parse_pairs(CLUSTERS["1"])]
    c1 = [(a, b) for a, b in c1 if a and b]
    c2 = [(to_res(a), to_res(b)) for a, b in parse_pairs(CLUSTERS["2"])]
    c2 = [(a, b) for a, b in c2 if a and b]
    c1res = sorted({r for p in c1 for r in p})
    c2res = sorted({r for p in c2 for r in p})
    a3 = set(ALPHA3)
    print(f"クラスター 1（タンパク質どうし {len(c1)} 本）: {c1}")
    print(f"  関与する残基 {c1res} / うち α3 の外: {[r for r in c1res if r not in a3]}")
    print(f"クラスター 2（{len(c2)} 本）: 関与残基 {c2res}")
    print(f"  うち α3 の外: {[r for r in c2res if r not in a3]}\n")

    # ---------------- W ----------------
    prot, ca = residue_atoms(PDB, "A", sidechain_only=True)
    lig, _ = residue_atoms(PDB, "B", sidechain_only=False)
    X = np.array([ca[r] for r in rn])
    lx = np.array([a for v in lig.values() for a in v])
    dist_lig = np.array(
        [np.linalg.norm(np.array(prot[r])[:, None, :] - lx[None, :, :], axis=-1).min()
         for r in rn]
    )
    a3r = [r for r in ALPHA3 if r in idx]
    face = [r for r in rn if dist_lig[idx[r]] < 5.0 and r not in a3]
    si = [idx[r] for r in a3r]
    ti = [idx[r] for r in face]

    backend = esmc.ESMCBackend(MODEL, device=DEVICE)
    Ws: dict[str, np.ndarray] = {}
    with np.load(
        ROOT / "cache/J" / f"{MODEL}_pdz3_1be9A_{DEVICE}.npz", allow_pickle=False
    ) as z:
        assert str(z["sequence"]) == seq
        Ws["Jacobian"] = jac.jacobian_to_W(z["J"].astype(np.float32), CFG)
    Ws["W^mask"] = mask_mod.mask_to_W(backend, seq, CFG, batch_size=20)
    Ws["attention"] = attn_mod.attention_to_W(backend.attention(seq), CFG)
    Ws["構造(参照)"] = structure_W(rn)
    iu = np.triu_indices(n, k=1)
    n_edges = int((Ws["構造(参照)"][iu] > 0).sum())
    for k in list(Ws):
        Ws[k] = match_density(Ws[k], n_edges)
    full = {}
    for k, W in Ws.items():
        full[k] = W
        full[f"{k} / B8"] = match_density(seq_gap_profile_W(W), n_edges)

    # ---------------- (A) 辺のレベル：α3 に接する辺の中での順位 ----------------
    print("=" * 88)
    print("### (A) 辺 ── α3 に接する辺の中で、クラスター 1 の 6 本は上位に来るか")
    print("=" * 88)
    print("ソース = α3、シンク = 結合面。α3 直結の辺は自明に電流が大きいので、")
    print("**α3 に接する辺どうしの順位**で問う。n は α3 に接する辺の総数。\n")
    cand = [(i, j) for i in range(n) for j in range(n)
            if i < j and ((rn[i] in a3) != (rn[j] in a3))]
    target = {(min(idx[a], idx[b]), max(idx[a], idx[b])) for a, b in c1
              if (a in a3) != (b in a3)}
    print(f"クラスター 1 のうち『α3 と非 α3 を結ぶ』辺: "
          f"{[(rn[i], rn[j]) for i, j in sorted(target)]}\n")
    print(f"{'W':<18}{'辺の候補数':>10}{'|F| 順位（中央値）':>20}{'W 順位（中央値）':>18}{'上位10に入る数':>14}")
    print("  " + "-" * 80)
    for wname, W in full.items():
        P = g.pinv_laplacian(g.laplacian(W))
        phi = g.potential(P, si, sink=ti)
        F = np.abs(g.edge_currents(W, phi))
        pool = [(i, j) for i, j in cand if W[i, j] > 0]
        if not pool:
            print(f"{wname:<18}{'—':>10}")
            continue
        fv = np.array([F[i, j] for i, j in pool])
        wv = np.array([W[i, j] for i, j in pool])
        fr = np.argsort(np.argsort(-fv)) + 1
        wr = np.argsort(np.argsort(-wv)) + 1
        hit = [k for k, e in enumerate(pool) if e in target]
        if not hit:
            print(f"{wname:<18}{len(pool):>10}{'辺が無い':>20}")
            continue
        print(f"{wname:<18}{len(pool):>10}{np.median(fr[hit]):>20.0f}"
              f"{np.median(wr[hit]):>18.0f}{int((fr[hit] <= 10).sum()):>14}"
              f"  /{len(hit)} 本中")

    # ---------------- (B) 残基のレベル ----------------
    print("\n" + "=" * 88)
    print("### (B) 残基 ── 非 α3 残基の中で、Stock のクラスター残基は上位に来るか")
    print("=" * 88)
    t1 = [r for r in c1res if r not in a3]
    t2 = [r for r in c2res if r not in a3]
    t12 = sorted(set(t1) | set(t2))
    print(f"標的 クラスター1 {t1} / クラスター2 {t2} / 和集合 {t12}")
    pool_r = [r for r in rn if r not in a3]
    print(f"母集団 {len(pool_r)} 残基（α3 を除く。シンクは残す ─ 結合面こそ行き先なので）\n")
    print(f"{'W':<18}{'読み出し':<12}" + "".join(f"{r:>7}" for r in t12)
          + f"{'中央順位':>10}{'上位20':>8}")
    print("  " + "-" * (30 + 7 * len(t12) + 18))
    for wname, W in full.items():
        P = g.pinv_laplacian(g.laplacian(W))
        hub = hubness_field(W, P)
        phi = g.potential(P, si, sink=ti)
        I = g.node_currents(g.edge_currents(W, phi))
        cond = I / (I.sum() or 1) - hub / (hub.sum() or 1)
        keep = np.array([r not in a3 for r in rn])
        ki = np.array([i for i in range(n) if keep[i]])
        pos = {rn[i]: k for k, i in enumerate(ki)}
        for lab, s in (("I_m", I[ki]), ("導管スコア", cond[ki])):
            order = np.argsort(np.argsort(-s)) + 1
            rk = [int(order[pos[r]]) for r in t12]
            print(f"{wname:<18}{lab:<12}" + "".join(f"{v:>7}" for v in rk)
                  + f"{np.median(rk):>10.0f}{sum(v <= 20 for v in rk):>8}")

    print("\n" + "=" * 88)
    print("【注意】2026-11-20 のパイロット。設定 1 つ、振っていない。")
    print("Stock らのクラスターは MD 由来の仮説であって実測ではない。一致しても『同じ MD 的描像』まで。")
    print("クラスター 1 は α3 の端に集中しているので、ソース直結の自明さを常に差し引いて読む。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
