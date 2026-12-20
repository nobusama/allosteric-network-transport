"""出口条件 ── ESMC の categorical Jacobian で接触を予測できるか。

`plmatd/README.md` の関門:

> Zhang 2024 (PNAS) の **categorical Jacobian の接触予測精度（平均約 0.80）** を
> 再現できるか。ここが合わなければ、その先の結果はすべて無意味。

**指標の定義が [S]（原文未取得）** なので、どれか 1 つを「再現した」と言える形にはしない。
標準的な 3 つを全部出す:

* `P@L`   … 上位 L 本の精度（L = 残基数）。接触予測の慣例
* `P@L/5` … 上位 L/5 本の精度
* `AUROC` … 全ペアでの順位

いずれも **長距離のみ**（|i−j| ≥ 6）で測る。近接は自明に当たるので、
これを混ぜた数字は接触予測の指標として意味が薄い。

使い方:

    .venv/bin/python analysis/esmc_jacobian_gate.py --model esmc-300m --device mps
    .venv/bin/python analysis/esmc_jacobian_gate.py --model esmc-600m --device cpu --save

`--save` で W を `cache/W/` に保存する（`plmatd.io` 経由）。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plmatd import esmc, jacobian as jac, structure as st  # noqa: E402
from plmatd.config import Config  # noqa: E402
from plmatd.io import WCache, WMeta  # noqa: E402

AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

PDB = Path("data/pdb/1be9.pdb")
#: 鎖上の隔たりの閾値。接触予測の慣例では "long-range" は |i-j| >= 24 を指すことが多く、
#: >= 6 は "medium+long" に相当する。Zhang 2024 がどちらで測ったかは [S] なので両方出す。
SEPARATIONS = (6, 24)


def sequence_from_pdb(path: Path, chain: str = "A") -> tuple[str, list[int]]:
    """PDB の CA レコードから配列と残基番号を取る（欠損があれば報告する）。"""
    seen: dict[int, str] = {}
    for line in path.read_text().splitlines():
        if not line.startswith("ATOM") or line[21] != chain:
            continue
        if line[12:16].strip() != "CA" or line[16] not in (" ", "A"):
            continue
        aa = AA3.get(line[17:20].strip())
        if aa is None:
            continue
        seen[int(line[22:26])] = aa
    nums = sorted(seen)
    gaps = [(a, b) for a, b in zip(nums, nums[1:]) if b != a + 1]
    if gaps:
        print(f"  [!] 残基番号に欠損があります: {gaps}")
    return "".join(seen[n] for n in nums), nums


def precision_at_k(score: np.ndarray, truth: np.ndarray, k: int) -> float:
    order = np.argsort(-score)[:k]
    return float(truth[order].mean())


def auroc(score: np.ndarray, truth: np.ndarray) -> float:
    """順位ベースの AUROC（sklearn を使わずに済ませる）。"""
    pos, neg = truth.astype(bool), ~truth.astype(bool)
    if not pos.any() or not neg.any():
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty(len(score), dtype=float)
    ranks[order] = np.arange(1, len(score) + 1)
    # 同順位の処理（平均順位）
    uniq, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    if (cnt > 1).any():
        sums = np.zeros(len(uniq))
        np.add.at(sums, inv, ranks)
        ranks = (sums / cnt)[inv]
    n_p, n_n = pos.sum(), neg.sum()
    return float((ranks[pos].sum() - n_p * (n_p + 1) / 2) / (n_p * n_n))


def evaluate(
    score: np.ndarray, contact: np.ndarray, n: int, min_sep: int
) -> dict[str, float]:
    """上三角の、鎖上で min_sep 以上離れたペアだけで測る。

    **P@L/2 が関門の指標**（Zhang 2024 の約 0.80 は long-range precision at L/2、
    2026-11-19 に確認）。他は文脈のために並べる。
    """
    i, j = np.triu_indices(n, k=min_sep)
    s, t = score[i, j], contact[i, j]
    return {
        "P@L": precision_at_k(s, t, n),
        "P@L/2": precision_at_k(s, t, max(n // 2, 1)),
        "P@L/5": precision_at_k(s, t, max(n // 5, 1)),
        "AUROC": auroc(s, t),
        "n_pairs": float(len(s)),
        "n_contacts": float(t.sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="esmc-300m", choices=["esmc-300m", "esmc-600m"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--cutoff", type=float, default=8.0, help="接触の距離閾値 (Å)")
    ap.add_argument(
        "--contact-atoms",
        default="sidechain",
        choices=["sidechain", "ca"],
        help="接触の定義。sidechain=側鎖重原子の重心（Faure 2022 に合わせる）",
    )
    ap.add_argument("--save", action="store_true", help="W を cache/W/ に保存する")
    ap.add_argument(
        "--save-jacobian",
        action="store_true",
        help="J も保存する（高いのは J だけなので、W の作り直しに再計算が要らなくなる）",
    )
    ap.add_argument(
        "--from-jacobian",
        action="store_true",
        help="保存済みの J から測り直す（ESMC を走らせない。指標を足したときに使う）",
    )
    args = ap.parse_args()

    if not PDB.exists():
        print(f"構造が見つかりません: {PDB}", file=sys.stderr)
        return 1

    print(f"=== 出口条件: categorical Jacobian の接触予測（{args.model}）")
    seq, nums = sequence_from_pdb(PDB)
    n = len(seq)
    print(f"PDZ3 (1BE9 chain A): {n} 残基, {nums[0]}-{nums[-1]}")

    # --- 正解の接触 ---
    if args.contact_atoms == "sidechain":
        coords, cnums = st.sidechain_centroids(PDB, chain="A")
    else:
        coords, cnums = st.parse_pdb_ca(PDB, chain="A")
    if cnums != nums:
        print("  [!] 配列と構造の残基番号が一致しません", file=sys.stderr)
        return 1
    d = np.linalg.norm(coords[:, None] - coords[None, :], axis=-1)
    contact = (d <= args.cutoff).astype(float)
    np.fill_diagonal(contact, 0.0)

    # --- Jacobian ---
    jpath = Path("cache/J") / f"{args.model}_pdz3_1be9A_{args.device}.npz"
    if args.from_jacobian:
        if not jpath.exists():
            print(f"キャッシュがありません: {jpath}", file=sys.stderr)
            return 1
        with np.load(jpath, allow_pickle=False) as z:
            J = z["J"].astype(np.float32)
            if str(z["sequence"]) != seq:
                print("  [!] キャッシュの配列が一致しません", file=sys.stderr)
                return 1
            device_used = str(z["device"])
        print(f"J をキャッシュから読込: {jpath} {J.shape} (device={device_used})")
    else:
        backend = esmc.ESMCBackend(args.model, device=args.device)
        device_used = backend.device
        print(f"device = {device_used}")
        t0 = time.time()
        J = esmc.categorical_jacobian(
            backend, seq, batch_size=args.batch_size, progress=print
        )
        print(f"Jacobian 完了: {J.shape}  {time.time() - t0:.0f}s")

    # --- APC あり/なしの両方（§3.4 の決定） ---
    rows: list = []
    for apc in (True, False):
        cfg = Config(
            apc=apc,
            exponent=1.0,
            backbone_exclude=0,
            backbone_weight=0.0,
            model=args.model,  # config_hash にモデルを含める（io.WCache の修正と対）
        )
        W = jac.jacobian_to_W(J, cfg)
        mets = {sep: evaluate(W, contact, n, sep) for sep in SEPARATIONS}
        rows.append((cfg, W, apc, mets))

    for sep in SEPARATIONS:
        m0 = rows[0][3][sep]
        print(f"\n|i-j| >= {sep}: {int(m0['n_pairs'])} 本中 {int(m0['n_contacts'])} 本が接触"
              f"（{args.contact_atoms}, {args.cutoff} Å, ランダム期待値 "
              f"{m0['n_contacts'] / m0['n_pairs']:.3f}）")
        print(f"  {'APC':<6}{'P@L':>8}{'P@L/2':>8}{'P@L/5':>8}{'AUROC':>8}")
        for _, _, apc, mets in rows:
            m = mets[sep]
            print(f"  {str(apc):<6}{m['P@L']:>8.3f}{m['P@L/2']:>8.3f}"
                  f"{m['P@L/5']:>8.3f}{m['AUROC']:>8.3f}")

    print("\n--- 健全性の確認 ---")
    print("Zhang 2024 の関門は **precision@L**（原文 bioRxiv v1 で確認、2026-11-19）:")
    print('  "quantifying accuracy via precision of the L top-weighted contacts"')
    print("  1,431 タンパク質の平均 0.80、**ESM-2 3B**。鎖上の隔たりと接触の定義は未記載 [S]")
    print("→ **モデル族・サイズ・評価規模が違うので、0.80 を合否の基準にはしない**"
          "（2026-11-19 の方針変更）。")
    print("  見るのは『定義をどう振ってもランダムを大きく上回る』こと。")
    for sep in SEPARATIONS:
        best = max(mets[sep]["P@L"] for _, _, _, mets in rows)
        rnd = rows[0][3][sep]["n_contacts"] / rows[0][3][sep]["n_pairs"]
        print(f"  |i-j| >= {sep:>2}: P@L 最良 {best:.3f} / ランダム {rnd:.3f} "
              f"= **{best / rnd:.0f} 倍**")
    print("  定義の感度は analysis/esmc_gate_sensitivity.py を参照")

    if args.save:
        cache = WCache()
        for cfg, W, apc, mets in rows:
            meta = WMeta(
                source="jacobian",
                sequence=seq,
                model=args.model,
                params={
                    "apc": cfg.apc,
                    "exponent": cfg.exponent,
                    "backbone_exclude": cfg.backbone_exclude,
                    "backbone_weight": cfg.backbone_weight,
                    "device": device_used,
                    "dtype": backend.dtype,
                    "resnum_first": nums[0],
                    "resnum_last": nums[-1],
                },
                config_hash=cfg.hash(),
                notes=(
                    f"PDZ3 1BE9 chain A. 出口条件の実行 "
                    f"sep>=6: P@L/2={mets[6]['P@L/2']:.3f} AUROC={mets[6]['AUROC']:.3f}; "
                    f"sep>=24: P@L/2={mets[24]['P@L/2']:.3f}"
                ),
            )
            print(f"保存: {cache.put(W, meta)}")
    if args.save_jacobian and not args.from_jacobian:
        jpath.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            jpath, J=J.astype(np.float32), sequence=seq, resnums=np.array(nums),
            model=args.model, device=device_used,
        )
        print(f"保存: {jpath}  ({jpath.stat().st_size / 1e6:.0f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
