"""パイロット ── attention の「集中」は配列位置の人工物か（2026-11-19）。

なぜ必要か:
  `pilot_paths_three_ways.py` で attention は最も集中して見えた（50% が 7 本、構造 W は 17 本）。
  しかし経路の中身は `372 → 367 → 359 → 357 → 353 → 341` のように
  **配列を 3〜4 残基ずつ単調に下る長い鎖**で、`pilot_time_evolution.py` では
  ATD の到達順序を**完全に逆**（ρ = −0.97）に再現し、経路外の対照 Y392 が
  経路残基より**先に**温まった。

仮説:
  attention の W は本質的に **|i−j|（配列上の隔たり）の関数**であって、
  3 次元構造や進化の結合を見ていない。

対照:
  (1) |i−j| が各 W をどれだけ説明するか（attention だけ高いか）
  (2) **|i−j| しか知らないナルモデル W** を作り、同じ集中と同じ逆順序が出るか。
      出るなら attention は位置情報以上のものを持たない
  (3) 短距離の辺を落としても集中が残るか（backbone_exclude 2 → 6）

(2) が本体。(1) は記述、(3) は頑健性。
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
from plmatd.config import Config  # noqa: E402
from plmatd.structure import contact_W  # noqa: E402
from pdz3_structure_diffusion import residue_atoms, PDB  # noqa: E402
from pilot_paths_three_ways import CFG, DEVICE, MODEL, match_density, pdz3_sequence, structure_W, structure_label  # noqa: E402
from pilot_time_evolution import ATD_ORDER, OFF_PATH, SOURCE, arrival_times  # noqa: E402


def seq_gap_profile_W(W: np.ndarray) -> np.ndarray:
    """W を「|i−j| だけの関数」に潰したナルモデル W。

    各隔たり d について W の平均を取り、全ペアにその値を入れる。
    位置情報以外を完全に捨てた W になる。
    """
    n = W.shape[0]
    i, j = np.indices((n, n))
    gap = np.abs(i - j)
    out = np.zeros_like(W, dtype=float)
    for d in range(1, n):
        m = gap == d
        vals = W[m]
        out[m] = vals.mean() if vals.size else 0.0
    np.fill_diagonal(out, 0.0)
    return out


def concentration(W: np.ndarray, si: int, ti: int) -> tuple[int, float, float, int]:
    P = g.pinv_laplacian(g.laplacian(W))
    phi = g.potential(P, si, sink=ti)
    paths = g.decompose_flow(
        g.edge_currents(W, phi), phi, si, ti, min_fraction=1e-4, max_paths=2000
    )
    if not paths:
        return 0, float("nan"), float("nan"), 0
    tot = sum(p.flow for p in paths)
    frac = np.array([p.flow / tot for p in paths])
    cum = np.cumsum(frac)
    return (
        len(paths),
        float(frac[0]),
        float(cum[min(4, len(cum) - 1)]),
        int(np.searchsorted(cum, 0.5) + 1),
    )


def atd_rho(W: np.ndarray, si: int, idx: dict[int, int], thresh: float = 0.003):
    ta = arrival_times(W, si, thresh)
    finite = np.isfinite(ta)
    order = np.full(len(ta), np.nan)
    order[finite] = np.argsort(np.argsort(ta[finite])) + 1
    named = list(ATD_ORDER)
    ours = np.array([order[idx[r]] for r in named])
    pub = np.array([ATD_ORDER[r] for r in named])
    ok = np.isfinite(ours)
    rho = spearmanr(pub[ok], ours[ok]).statistic if ok.sum() >= 3 else float("nan")
    return rho, order[idx[OFF_PATH]]


def main() -> int:
    seq, rn = pdz3_sequence()
    idx = {r: i for i, r in enumerate(rn)}
    n = len(seq)
    print(__doc__)
    print("=" * 78)

    backend = esmc.ESMCBackend(MODEL, device=DEVICE)
    raw: dict[str, np.ndarray] = {}
    with np.load(
        ROOT / "cache/J" / f"{MODEL}_pdz3_1be9A_{DEVICE}.npz", allow_pickle=False
    ) as z:
        J = z["J"].astype(np.float32)
    raw["Jacobian"] = jac.jacobian_to_W(J, CFG)
    A = backend.attention(seq)
    raw["attention"] = attn_mod.attention_to_W(A, CFG)
    raw["W^mask"] = mask_mod.mask_to_W(backend, seq, CFG, batch_size=20)
    prot, ca = residue_atoms(PDB, "A", sidechain_only=True)
    X = np.array([ca[r] for r in rn])
    raw["構造(参照)"] = structure_W(rn)

    iu = np.triu_indices(n, k=1)
    n_edges = int((raw["構造(参照)"][iu] > 0).sum())
    gap = np.abs(iu[0] - iu[1])
    D = np.linalg.norm(X[:, None] - X[None, :], axis=-1)[iu]

    # ---------------- (1) |i-j| がどれだけ W を説明するか ----------------
    print("### (1) 各 W が |i−j| と 3D 距離にどれだけ従うか（密度を揃える前の生の W）")
    print(f"{'W':<14}{'ρ(W, |i−j|)':>14}{'ρ(W, 3D距離)':>14}")
    for k, W in raw.items():
        print(f"{k:<14}{spearmanr(W[iu], gap).statistic:>14.3f}"
              f"{spearmanr(W[iu], D).statistic:>14.3f}")
    print("  （負で絶対値が大きいほど「近いペアほど重い」。attention だけ |i−j| に強く従えば人工物の証拠）\n")

    # ---------------- (2) |i-j| しか知らないナルモデル W ----------------
    print("### (2) 本体の対照 ── |i−j| だけのナルモデル W と比べる")
    si, ti = idx[SOURCE], idx[341]
    tests = {}
    for k in ("attention", "Jacobian"):
        tests[k] = match_density(raw[k], n_edges)
        tests[f"{k} の |i−j| ナルモデル"] = match_density(seq_gap_profile_W(raw[k]), n_edges)
    tests["構造(参照)"] = match_density(raw["構造(参照)"], n_edges)
    print(f"{'W':<22}{'経路数':>7}{'最大':>8}{'上位5':>8}{'50%に必要':>11}"
          f"{'ρ(ATD)':>9}{'Y392':>7}")
    for k, W in tests.items():
        np_, top1, top5, n50 = concentration(W, si, ti)
        rho, off = atd_rho(W, si, idx)
        print(f"{k:<22}{np_:>7}{top1:>8.1%}{top5:>8.1%}{n50:>11}"
              f"{rho:>9.2f}{off if np.isfinite(off) else float('nan'):>7.0f}")
    print("  → ナルモデル W が attention と同じ数字を出すなら、attention は位置情報以上のものを持たない\n")

    # ---------------- (3) 短距離の辺を落としても残るか ----------------
    print("### (3) 頑健性 ── 短距離の辺を落とす（backbone_exclude 2 → 6 → 10）")
    print(f"{'W':<14}{'exclude':>9}{'経路数':>7}{'最大':>8}{'上位5':>8}{'50%に必要':>11}{'ρ(ATD)':>9}")
    for k in ("attention", "Jacobian", "構造(参照)"):
        for ex in (2, 6, 10):
            if k == "attention":
                W = attn_mod.attention_to_W(A, Config(**{**CFG.__dict__, "backbone_exclude": ex}))
            elif k == "Jacobian":
                W = jac.jacobian_to_W(J, Config(**{**CFG.__dict__, "backbone_exclude": ex}))
            else:
                W = raw["構造(参照)"].copy()
                i2, j2 = np.indices(W.shape)
                W[np.abs(i2 - j2) < ex] = 0.0
            W = match_density(W, n_edges)
            np_, top1, top5, n50 = concentration(W, si, ti)
            rho, _ = atd_rho(W, si, idx)
            print(f"{k:<14}{ex:>9}{np_:>7}{top1:>8.1%}{top5:>8.1%}{n50:>11}{rho:>9.2f}")
    print("\n" + "=" * 78)
    print("【注意】2026-11-19 のパイロット。設定は exclude 以外 1 つに固定。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
