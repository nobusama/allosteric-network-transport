"""パイロット ── exp(−tL) で「次第に広がる」様子を ATD 2005 の到達順序と比べる（前半 A）。

2026-11-19 実行。**設定 1 つ固定、凍結前のパイロット。**

対になる 2 つの読み出し（§5.12）:
  * **並行する経路** … L⁺ の電流を経路に分解（`pilot_paths_three_ways.py`、済み）
  * **次第に広がる様子** … exp(−tL) の時間発展（これ）

ATD 2005 の公表された時間経過（本文・Fig. 4）:
    H372 を加熱 → I327・F325（約 2 ps）→ コア → I341（約 5 ps）  ＋ A347, L353

残基番号の対応（§5.11 #8）: ATD 本文の「位置 29」が F325 なので **offset = 296**。
したがって ATD の陰性対照「Tyr96」は **Y392**（実際に Tyr であることを確認済み）。

主張してよいこと / いけないこと（2026-10-02 決定）:
  * 言ってよい … 「グラフ上の拡散が ATD の MD と同じ順に広がるか」（モデル同士の比較）
  * 言ってはいけない … 「実際のタンパク質の中でこの順に伝わる」（実時間の主張）
  時間は無次元の λ₂t で測り、ps との対応は決めない（順位だけ比べるので不要）。

**弱点を先に書いておく**（§5.12）: 比べられるのは公表された約 5 残基の順序だけで、
n=5 の順位相関は定量比較としては薄い。結論は「大筋で一致するか」にとどめる。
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

SOURCE = 372
# ATD 2005 の公表順序。I327 と F325 は同程度（約 2 ps）なので同順位扱い。
ATD_ORDER = {327: 1.5, 325: 1.5, 341: 3, 347: 4, 353: 5}
OFF_PATH = 392  # ATD の陰性対照 Tyr96
THRESHOLDS = (0.003, 0.01, 0.03)


def arrival_times(
    W: np.ndarray, src: int, thresh: float, n_steps: int = 4000
) -> np.ndarray:
    """各残基が閾値を超える無次元時間 λ₂t。超えなければ inf。"""
    L = g.laplacian(W)
    hk = g.HeatKernel.from_laplacian(L)
    lam2 = hk.lambda2
    n = W.shape[0]
    T0 = np.zeros(n)
    T0[src] = 1.0
    # λ₂t を対数格子で 1e-4 〜 1e2 まで
    taus = np.logspace(-4, 2, n_steps)
    out = np.full(n, np.inf)
    for tau in taus:
        T = hk.evolve(tau / lam2, T0)
        hit = (T >= thresh) & ~np.isfinite(out)
        out[hit] = tau
        if np.isfinite(out).all():
            break
    return out


def main() -> int:
    seq, rn = pdz3_sequence()
    idx = {r: i for i, r in enumerate(rn)}
    inv = {i: r for r, i in idx.items()}
    print(__doc__)
    print("=" * 76)
    print(f"PDZ3 {len(seq)} 残基 / ソース = {SOURCE} (H372) / config_hash = {CFG.hash()}")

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
    Ws["構造(参照)"] = structure_W(rn)

    # 経路分解と同じく密度を揃える（揃えないと比較にならない）
    iu = np.triu_indices(len(rn), k=1)
    n_edges = int((Ws["構造(参照)"][iu] > 0).sum())
    for k in list(Ws):
        Ws[k] = match_density(Ws[k], n_edges)
    print(f"密度を揃えた（上三角 {n_edges} 本）\n")

    si = idx[SOURCE]
    named = list(ATD_ORDER)
    pub = np.array([ATD_ORDER[r] for r in named])

    for thresh in THRESHOLDS:
        print("=" * 76)
        print(f"### 閾値 {thresh}（ソースの初期値を 1 とした温度）")
        print("=" * 76)
        hdr = f"{'W':<14}" + "".join(f"{r:>8}" for r in named)
        print(hdr + f"{'ρ(ATD)':>9}{'Y392':>8}{'到達数':>8}")
        print("  " + "-" * (len(hdr) + 24))
        print(f"{'(ATD 2005)':<14}" + "".join(f"{ATD_ORDER[r]:>8.1f}" for r in named)
              + f"{'—':>9}{'対照':>8}{'—':>8}")
        for wname, W in Ws.items():
            ta = arrival_times(W, si, thresh)
            # 到達順位（早い順）。inf は最下位扱い
            finite = np.isfinite(ta)
            order = np.full(len(ta), np.nan)
            order[finite] = np.argsort(np.argsort(ta[finite])) + 1
            ours = np.array([order[idx[r]] for r in named])
            ok = np.isfinite(ours)
            rho = spearmanr(pub[ok], ours[ok]).statistic if ok.sum() >= 3 else np.nan
            off = order[idx[OFF_PATH]]
            cells = "".join(
                f"{ours[k]:>8.0f}" if np.isfinite(ours[k]) else f"{'—':>8}"
                for k in range(len(named))
            )
            print(f"{wname:<14}{cells}{rho:>9.2f}"
                  f"{off if np.isfinite(off) else float('nan'):>8.0f}"
                  f"{int(finite.sum()):>8}")
        print()

    # 最も早く温まる 10 残基（閾値 0.01）
    print("=" * 76)
    print("### 最も早く閾値 0.01 を超える 10 残基（ATD の経路残基を ★ で示す）")
    for wname, W in Ws.items():
        ta = arrival_times(W, si, 0.01)
        ranked = [inv[i] for i in np.argsort(ta) if np.isfinite(ta[i])][:11]
        ranked = [r for r in ranked if r != SOURCE][:10]
        s = "  ".join(f"{'★' if r in ATD_ORDER else ''}{r}" for r in ranked)
        print(f"  {wname:<14} {s}")

    print("\n" + "=" * 76)
    print("【注意】2026-11-19 のパイロット。設定 1 つ、振っていない。")
    print("n=5 の順位相関なので、結論は「大筋で一致するか」にとどめる（§5.12）。")
    print("対称な W では逆向き（F325 → H372）は相反性で自動的に成り立つ。別途示す必要はない。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
