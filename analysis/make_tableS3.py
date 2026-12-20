"""S1 の表 3 ── Ohm と共進化を同じ回帰に乗せる（2026-11-22、外部査読の検出力への答え）。

先に 5 閾値それぞれでログを作る:
  export PLMATD_EC_PDZ3=data/b4a/pdz3_n30000.ec
  for c in 5.5 5.75 6.0 6.5 7.0; do
    PLMATD_STRUCT=sc$c python analysis/pdz3_b4b_ohm.py        > $LOGS/ohm_$c.log
    PLMATD_STRUCT=sc$c python analysis/pdz3_b4a_evcouplings.py > $LOGS/b4a_$c.log
  done
LOGS は環境変数 PLMATD_B4_LOGS で渡す。出力は paper/tableS3_established.tex。
"""
import re
from pathlib import Path
import os
O = Path(os.environ["PLMATD_B4_LOGS"])
CUTS = ["5.5", "5.75", "6.0", "6.5", "7.0"]
Y = [r"$\Delta\Delta\Delta G$, deleted C-terminus", r"$\Delta\Delta G$, first binding step"]
rows = []
for c in CUTS:
    ohm = (O / ("ohm_%s.log" % c)).read_text()
    b4a = (O / ("b4a_%s.log" % c)).read_text()
    om = re.findall(r"ΔR² = ([+-][\d.]+)\s+p\(入れ子F\) = ([\d.]+)", ohm)
    orho = re.findall(r"生の Spearman ρ\(Ohm,.*?= ([+-][\d.]+)", ohm)
    bm = re.findall(r"B4a_top5\s+([+-][\d.]+)\s+([\d.]+)\s+([+-][\d.]+)", b4a)
    rows.append((c, om, orho, bm))
f = lambda v: v.replace("+", "$+$").replace("-", "$-$")
out = [r"\begin{tabular}{lllrrr}", r"\hline",
       r"method & \AA & measured quantity & raw $\rho$ & $\Delta R^2$ & $p$ \\", r"\hline"]
for name in ("Ohm (structure)", "coevolution (sequence)"):
    for i, (c, om, orho, bm) in enumerate(rows):
        for k in (0, 1):
            if name.startswith("Ohm"):
                rho = orho[k]; dr2, p = om[k]
            else:
                dr2, p, rho = bm[k]
            lab = name if (i == 0 and k == 0) else ""
            out.append("%s & %s & %s & %s & %s & %s \\\\" % (
                lab, c if k == 0 else "", Y[k], f(rho), f(dr2), p))
    out.append(r"\hline")
out.append(r"\end{tabular}")
OUT = Path(__file__).resolve().parent.parent / "out" / "tableS3_established.tex"
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(out) + "\n")
print("\n".join(out[:7]))
