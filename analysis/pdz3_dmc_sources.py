"""2 重変異サイクルとの照合 ── ソースを H372 とリガンドに置く（2026-11-21）。

**位置づけ（α3 軸と対になる）**

PDZ3 には**摂動の出発点が違う実験が 3 つ**ある。本手法はソースを移すだけで 3 つすべてに
対応できる（ATD はソースごとに MD を走らせ直す必要がある）。本スクリプトは残り 2 軸を埋める。

| 軸 | 実験 | ソース | 単位 |
|---|---|---|---|
| 1 | **Chi … Jemth, *PNAS* 2008** | **H372 ── ATD 2005 と同一** | 残基 × H372Y の ΔΔΔG |
| 2 | **Laursen … *PNAS* 2020** | CRIPT の P-2（Thr7）側鎖 | 残基 × リガンド側鎖の ΔΔΔG |
| 3 | Hidalgo-Carcedo … Lehner 2026 | α3 | 既出（`pdz3_alpha3_controlled.py`） |

**ここが鋭い理由 ── 軸 1 では ATD の公表経路と実験が食い違っている**

Chi 2008 の結合は **H372–F325 = 0.3（p=0.79）、H372–I341 = 0.0（p=0.60）**。
**ATD 2005 の公表経路の終点 I341 が、熱力学的には H372 と結合していない。**
一方で強く結合したのは **G329（1.5）・A376G（0.7, p=0.97）・V362（0.6, p=0.95）で、
どれも ATD の経路に入っていない**。

**測ること（計算の前に宣言する）**

  T1 各 W の読み出し（φ・1/R）と ΔΔΔG の Spearman。**距離を統制した偏相関も出す。**
  T2 **本題**：測定された残基を読み出しで並べたとき、上位に来るのは
     **ATD の公表経路の残基**か、**実験で結合した残基**か。
  T3 距離だけでどこまで説明できるか（Chi 2008 自身が 5–20 Å で R²=0.74 と報告している）。
  T4 B8 ナルモデル（配列位置だけの W）が同じ成績を出すか。

**判定（事前に宣言する。結果を見てから書き換えない）**

* **T2 で実験側（329/376/362）が上位に来る** → 伝導の地図は、目視で取り出した 1 本の経路より
  実験に忠実である。4 節の主張（経路は 1 本ではない）に**実験側の独立な証拠**が付く
* **T2 で ATD 側（325/341）が上位に来る** → グラフは ATD と同じ偏り（おそらく距離）を共有しており、
  実験は両方を否定している。**この場合も報告する。**4 節は「グラフは ATD の誤りを再現する」になる
* **どちらでもなく構造が出ない** → n が小さすぎた。そう書く

**検定にはしない（事前の制約）**

* **n = 10〜14。**Chi 2008 自身が距離との線形減衰（R²=0.74）を報告しているので、
  距離を統制した検定の検出力はない。**パターンの一致／不一致として報告する。**
* Chi 2008 の数値は PMC の HTML から抽出した **[S]**。外部に出す前に PDF と照合する。
* 1 残基に複数の変異体があるとき（A376G / A376V）は
  **主 = `probability_gt0` が最大のもの、感度 = 全変異体の平均**。これも事前に決めた。

ハイパラは §9 の凍結に従う（config も接触定義の格子も動かさない）。
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from plmatd import attention as attn_mod  # noqa: E402
from plmatd import esmc, graph as g, jacobian as jac, mask as mask_mod  # noqa: E402
from pdz3_structure_diffusion import residue_atoms, PDB  # noqa: E402
from pilot_attention_artifact import seq_gap_profile_W  # noqa: E402
from pilot_paths_three_ways import (  # noqa: E402
    CFG, DEVICE, MODEL, match_density, pdz3_sequence, structure_W, structure_label,
)

CHI = ROOT / "data/pdz3/chi2008/chi2008_table1.tsv"
LAURSEN = ROOT / "data/pdz3/laursen2020/pnas.2007201117.sd01.xlsx"

ATD_SOURCE = 372                      # ATD 2005 の加熱残基
ATD_PATH = [327, 325, 341]            # 公表経路（372 → 327 → 325 → 341）
LIGAND_CHAIN = "B"
P_MINUS_2, P_MINUS_3 = 7, 6           # 1BE9 chain B は K5 Q6 T7 S8 V9
LIGAND_CUT = 5.0                      # リガンド側鎖に接する残基をソースにする閾値


def _num(x) -> float:
    """'−0.2 (0.5)' → -0.2。全角マイナス・括弧内の誤差・nd を処理する。"""
    if x is None:
        return float("nan")
    s = str(x).replace("−", "-").replace("–", "-").strip()
    if not s or s.lower() in {"nan", "nd", "nd‖", "none"}:
        return float("nan")
    m = re.match(r"^(-?\d+(?:\.\d+)?)", s)
    return float(m.group(1)) if m else float("nan")


def load_chi() -> pd.DataFrame:
    """H372Y との 2 重変異サイクル。残基ごとに主と感度の 2 定義を返す。"""
    d = pd.read_csv(CHI, sep="\t", dtype=str)
    rows = []
    for _, r in d.iterrows():
        v = str(r["PDZ_variant"])
        if "/H372Y" not in v:
            continue
        single = v.split("/")[0]
        resnum = int(re.match(r"^[A-Z](\d+)", single).group(1))
        rows.append(
            dict(variant=single, resnum=resnum,
                 dddg=_num(r["dddG_C_kcal_mol"]), prob=_num(r["probability_gt0"]))
        )
    df = pd.DataFrame(rows)
    out = []
    for rnum, grp in df.groupby("resnum"):
        # 主：probability_gt0 が最大の変異体（欠損は最下位扱い）
        best = grp.sort_values("prob", na_position="first").iloc[-1]
        out.append(dict(resnum=int(rnum), variant=best["variant"],
                        Y_main=best["dddg"], Y_sens=grp["dddg"].mean(),
                        prob=best["prob"], n_variants=len(grp)))
    return pd.DataFrame(out).sort_values("resnum").reset_index(drop=True)


def load_laursen() -> pd.DataFrame:
    """Dataset S1E の DDDG PDZ3。主 = P-2、感度 = P-3（6 AA）。"""
    d = pd.read_excel(LAURSEN, sheet_name="Dataset S1E (DDDDG)", header=None)
    p2, p3 = {}, {}
    block = None
    for i in range(len(d)):
        cells = d.iloc[i].tolist()
        head = str(cells[0])
        if "CRIPTP-2" in head.replace(" ", ""):
            block = "p2"
            continue
        if "CRIPTP-3" in head.replace(" ", ""):
            block = "p3"
            continue
        m = re.match(r"^([A-Z])(\d+)([A-Z])$", head.strip())
        if not m or block is None:
            continue
        vals = [c for c in cells[1:] if str(c) != "nan"]
        resnum = int(m.group(2))
        if block == "p2":
            # [DDDG PSG, SE, DDDG PDZ3, SE, DDDDG, SE]
            if len(vals) >= 3:
                p2[resnum] = _num(vals[2])
        else:
            # [PSG 6AA, SE, PSG 15AA, SE, PDZ3 6AA, SE, PDZ3 15AA, SE, ...]
            if len(vals) >= 5:
                p3[resnum] = _num(vals[4])
    rows = [dict(resnum=r, Y_main=p2.get(r, float("nan")), Y_sens=p3.get(r, float("nan")))
            for r in sorted(set(p2) | set(p3))]
    return pd.DataFrame(rows)


def ligand_source(rn: list[int], ligand_resnum: int) -> tuple[list[int], dict[int, float]]:
    """リガンドの指定残基の側鎖重原子に LIGAND_CUT 以内で接する蛋白質残基。"""
    prot0, _ = residue_atoms(PDB, "A", sidechain_only=True)
    lig0, _ = residue_atoms(PDB, LIGAND_CHAIN, sidechain_only=True)
    prot = {k: np.asarray(v, dtype=float) for k, v in prot0.items()}
    if ligand_resnum not in lig0:
        raise KeyError(f"リガンド残基 {ligand_resnum} が chain {LIGAND_CHAIN} にない")
    L = np.asarray(lig0[ligand_resnum], dtype=float)
    src, dist = [], {}
    for r in rn:
        if r not in prot:
            continue
        dmin = float(np.sqrt(((prot[r][:, None, :] - L[None, :, :]) ** 2).sum(-1)).min())
        dist[r] = dmin
        if dmin <= LIGAND_CUT:
            src.append(r)
    return src, dist


def min_sidechain_distance(rn: list[int], src: list[int]) -> dict[int, float]:
    """ソース集合から各残基への側鎖重原子の最短距離（交絡 B0）。"""
    prot0, _ = residue_atoms(PDB, "A", sidechain_only=True)
    prot = {k: np.asarray(v, dtype=float) for k, v in prot0.items()}
    out = {}
    for r in rn:
        if r not in prot:
            continue
        ds = []
        for s in src:
            if s in prot:
                ds.append(float(np.sqrt(
                    ((prot[r][:, None, :] - prot[s][None, :, :]) ** 2).sum(-1)).min()))
        out[r] = min(ds) if ds else float("nan")
    return out


def partial_spearman(x: np.ndarray, y: np.ndarray, *zs: np.ndarray) -> float:
    """共変量 zs の順位を線形に除いたあとの Spearman（n が小さいので目安）。

    §5.10 で信号を食ったのは**次数と rSASA** なので、距離だけでは足りない。
    ただし n が 10〜12 なので共変量を増やすほど自由度が尽きる。両方出して正直に並べる。
    """
    def rank(v):
        return pd.Series(v).rank().to_numpy()
    ok = np.isfinite(x) & np.isfinite(y)
    for z in zs:
        ok &= np.isfinite(z)
    # 事前に決めた規則：**共変量 1 本につき 5 点**。足りなければ数字を出さない
    # （n=7 に 3 共変量を入れると df が 3 になり、どんな値でも意味を持たない）
    if ok.sum() < max(5, 5 * len(zs)):
        return float("nan")
    rx, ry = rank(x[ok]), rank(y[ok])
    A = np.column_stack([np.ones(int(ok.sum()))] + [rank(z[ok]) for z in zs])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    return float(spearmanr(ex, ey).statistic)


def lehner_rsasa() -> dict[int, float]:
    """Lehner 2026 の rSASA_1be9（凍結した B7 と同じ定義）。312–377 のみ。"""
    from pilot_condition1 import XLSX
    d = pd.read_excel(XLSX, sheet_name=0)
    d = d[d["assay"].astype(str).str.contains("Binding", case=False, na=False)] \
        if "assay" in d.columns else d
    if "rSASA_1be9" not in d.columns or "Pos" not in d.columns:
        return {}
    return d.groupby("Pos")["rSASA_1be9"].first().to_dict()


def build_Ws(seq: str, rn: list[int]) -> dict[str, np.ndarray]:
    backend = esmc.ESMCBackend(MODEL, device=DEVICE)
    Ws: dict[str, np.ndarray] = {}
    jpath = ROOT / "cache/J" / f"{MODEL}_pdz3_1be9A_{DEVICE}.npz"
    with np.load(jpath, allow_pickle=False) as z:
        assert str(z["sequence"]) == seq
        Ws["Jacobian"] = jac.jacobian_to_W(z["J"].astype(np.float32), CFG)
    Ws["attention"] = attn_mod.attention_to_W(backend.attention(seq), CFG)
    Ws["W^mask"] = mask_mod.mask_to_W(backend, seq, CFG, batch_size=20)
    Ws["構造(参照)"] = structure_W(rn)

    iu = np.triu_indices(len(rn), k=1)
    n_edges = int((Ws["構造(参照)"][iu] > 0).sum())
    for k in list(Ws):
        Ws[k] = match_density(Ws[k], n_edges)
    # B8：配列隔たりだけの W（位置の人工物の基準線。Jacobian から作る）
    Ws["B8(位置のみ)"] = match_density(seq_gap_profile_W(Ws["Jacobian"]), n_edges)
    print(f"構造 W の定義: {structure_label()}　密度を {n_edges} 本に統一")
    return Ws


def run_axis(name: str, meas: pd.DataFrame, src_res: list[int],
             Ws: dict[str, np.ndarray], rn: list[int], idx: dict[int, int]) -> None:
    print("\n" + "=" * 78)
    print(f"【{name}】ソース = {src_res if len(src_res) <= 8 else str(len(src_res)) + ' 残基'}")
    meas = meas[meas["resnum"].isin(rn)].copy()
    meas = meas[~meas["resnum"].isin(src_res)]
    meas = meas[np.isfinite(meas["Y_main"])]
    print(f"測定された残基 {len(meas)} 個: {sorted(meas['resnum'].tolist())}")

    dist = min_sidechain_distance(rn, src_res)
    meas["dist"] = meas["resnum"].map(dist)
    si = [idx[r] for r in src_res]
    jj = [idx[r] for r in meas["resnum"]]

    # T3 距離だけ
    rho_d = spearmanr(meas["dist"], meas["Y_main"]).statistic
    print(f"\nT3 距離（側鎖最短）だけで ρ = {rho_d:+.3f}"
          f"　[Chi 2008 は 5–20 Å で距離と R²=0.74 を報告]")

    rs = lehner_rsasa()
    meas["rsasa"] = meas["resnum"].map(lambda r: rs.get(r, float("nan")))
    n_rs = int(np.isfinite(meas["rsasa"]).sum())
    Y = meas["Y_main"].to_numpy(float)
    D = meas["dist"].to_numpy(float)
    RS = meas["rsasa"].to_numpy(float)
    print(f"\nT1 読み出しと ΔΔΔG の Spearman（n = {len(meas)}。検定にはしない）")
    print(f"   共変量を足していく。§5.10 で信号を食ったのは**次数と rSASA**。"
          f"rSASA は Lehner の 312–377 のみで n = {n_rs}")
    print(f"{'W':<14}{'φ':>8}{'|dist':>8}{'|d+deg':>8}{'|d+rSASA':>10}"
          f"{'1/R':>8}{'|dist':>8}{'|d+deg':>8}{'|d+rSASA':>10}")
    best = {}
    for wname, W in Ws.items():
        P = g.pinv_laplacian(g.laplacian(W))
        phi = g.potential(P, si)[jj]
        invR = np.array([1.0 / g.effective_resistance(P, si, idx[r])
                         for r in meas["resnum"]])
        deg = W.sum(1)[jj]
        cells = []
        for v in (phi, invR):
            cells += [spearmanr(v, Y).statistic,
                      partial_spearman(v, Y, D),
                      partial_spearman(v, Y, D, deg),
                      partial_spearman(v, Y, D, RS)]
        print(f"{wname:<14}" + "".join(
            ("{:>+8.3f}" if i % 4 != 3 else "{:>+10.3f}").format(c)
            if np.isfinite(c) else ("{:>8}" if i % 4 != 3 else "{:>10}").format("n不足")
            for i, c in enumerate(cells)))
        best[wname] = (phi, invR)

    # 感度（第 2 定義）
    if np.isfinite(meas["Y_sens"]).sum() >= 5:
        print(f"\n   感度（第 2 定義, n = {int(np.isfinite(meas['Y_sens']).sum())}）: ", end="")
        sens = meas[np.isfinite(meas["Y_sens"])]
        js = [idx[r] for r in sens["resnum"]]
        for wname, W in Ws.items():
            P = g.pinv_laplacian(g.laplacian(W))
            r = spearmanr(g.potential(P, si)[js], sens["Y_sens"]).statistic
            print(f"{wname} φ {r:+.3f}　", end="")
        print()

    # T2 本題：上位に来るのは ATD 側か実験側か
    print(f"\nT2 測定された残基を φ で並べる（ATD の公表経路 = {ATD_PATH}）")
    atd_set = set(ATD_PATH) & set(meas["resnum"])
    top3_exp = meas.nlargest(3, "Y_main")["resnum"].tolist()
    print(f"   この測定集合に含まれる ATD の経路残基: {sorted(atd_set) or 'なし'}")
    print(f"   実験で最も結合した 3 残基: {top3_exp}")
    hdr = f"{'残基':<7}{'ΔΔΔG':>8}{'距離Å':>7}"
    for wname in Ws:
        hdr += f"{wname[:9]:>11}"
    print("   " + hdr)
    order = meas.sort_values("Y_main", ascending=False)
    for _, row in order.iterrows():
        r = int(row["resnum"])
        tag = "◆ATD" if r in atd_set else ("●実験" if r in top3_exp else "")
        line = f"{str(r) + tag:<7}{row['Y_main']:>+8.2f}{row['dist']:>7.1f}"
        for wname in Ws:
            phi = best[wname][0]
            rank = int((phi > phi[list(meas['resnum']).index(r)]).sum()) + 1
            line += f"{rank:>7}/{len(meas):<3}"
        print("   " + line)
    print(f"   （数字は φ の順位。1 = ソースから最も届きやすい）")

    for wname in Ws:
        phi = best[wname][0]
        rk = {int(r): int((phi > phi[i]).sum()) + 1
              for i, r in enumerate(meas["resnum"])}
        atd_md = np.median([rk[r] for r in atd_set]) if atd_set else float("nan")
        exp_md = np.median([rk[r] for r in top3_exp])
        verdict = "実験側が上" if exp_md < atd_md else ("ATD 側が上" if atd_md < exp_md else "同じ")
        print(f"   {wname:<16} ATD 側の中央順位 {atd_md:>5.1f}　"
              f"実験側 {exp_md:>5.1f}　→ {verdict}")


def main() -> int:
    seq, rn = pdz3_sequence()
    idx = {r: i for i, r in enumerate(rn)}
    print(f"PDZ3 {len(seq)} 残基 {rn[0]}-{rn[-1]} / config_hash = {CFG.hash()}")
    print(f"PLMATD_STRUCT = {os.environ.get('PLMATD_STRUCT', '(既定)')}")

    Ws = build_Ws(seq, rn)

    chi = load_chi()
    print(f"\nChi 2008: {len(chi)} 残基"
          f"（複数変異体あり = {chi[chi['n_variants'] > 1]['resnum'].tolist()}）")
    run_axis("軸 1　H372 ソース（Chi 2008）── ATD と同一のソース",
             chi, [ATD_SOURCE], Ws, rn, idx)

    lau = load_laursen()
    src2, _ = ligand_source(rn, P_MINUS_2)
    print(f"\n\nLaursen 2020: P-2 (Thr{P_MINUS_2}) 側鎖に {LIGAND_CUT} Å 以内 = {src2}")
    run_axis("軸 2　リガンド P-2 ソース（Laursen 2020）", lau, src2, Ws, rn, idx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
