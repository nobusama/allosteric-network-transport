"""図 7 ── α3 軸を構造の上に 3 枚並べる（2026-11-22、user の指示）。

本文で唯一 46 残基の連続した実測と接する軸（α3 → 結合面、Lehner 2026）なのに、
空間的な図が無かった。**計算・実測・交絡**を同じ視点・同じ順位表示で並べると、
「生の相関は +0.49〜+0.62 あるのに共変量を入れると ΔR² ≈ 0 になる」理由が目で見える。

**単位の違う量を同じ色に載せない** ── 3 枚すべて**評価 46 残基の中での順位**に直してから
着色する（図 6 の下段と同じ規約。外部査読の但し書き）。
3 枚目は溶媒露出度の順位を**反転**して「埋もれているほど熱い」向きに揃える。

入力: figures/fig7_alpha3.json（`analysis/figure_alpha3_maps.py` が書く）
出力: figures/fig7_map_calc.png / fig7_map_exp.png / fig7_map_buried.png
実行: pymol -cq analysis/pymol/fig_alpha3_maps.py   （図のスクリプトが自分で呼ぶ）
"""
import json
import os

from pymol import cmd

ROOT = os.environ.get("PLMATD_ROOT", os.getcwd())
assert os.path.isfile(os.path.join(ROOT, "data/pdb/1be9.pdb")), f"root が違う: {ROOT}"
FIG = os.path.join(ROOT, "figures")
W, H = 1200, 1000


def setup():
    cmd.reinitialize()
    cmd.load(os.path.join(ROOT, "data/pdb/1be9.pdb"), "pdz3")
    cmd.hide("everything")
    cmd.show("cartoon", "pdz3 and chain A and polymer")
    cmd.color("grey85", "pdz3 and chain A")
    cmd.set("cartoon_transparency", 0.45, "pdz3 and chain A")
    cmd.show("sticks", "pdz3 and chain B and polymer and not hydro")
    cmd.color("grey60", "pdz3 and chain B")
    cmd.set("stick_radius", 0.12, "pdz3 and chain B")
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("antialias", 2)
    cmd.set("ray_shadows", 0)
    cmd.set("specular", 0.10)
    cmd.set("depth_cue", 0)
    cmd.set("ambient", 0.40)
    cmd.set("orthoscopic", 1)
    cmd.set("field_of_view", 20.0)
    cmd.set_view(json.load(open(os.path.join(FIG, "fig1A_labels.json")))["view"])


def draw(values, lo, hi, out, source, sink):
    """評価残基を球にして順位で着色。ソースは灰のスティック、シンクは細い線。"""
    cmd.hide("spheres", "pdz3")
    cmd.alter("pdz3 and chain A", "b=0.0")
    sel = "+".join(str(r) for r in values)
    cmd.show("spheres", f"pdz3 and chain A and resi {sel} and not hydro "
                        "and not name N+C+O")
    cmd.set("sphere_scale", 0.42, f"pdz3 and chain A and resi {sel}")
    for r, v in values.items():
        cmd.alter(f"pdz3 and chain A and resi {r}", f"b={float(v)}")
    cmd.sort()
    cmd.spectrum("b", "grey80_yellow_red", f"pdz3 and chain A and resi {sel}",
                 minimum=lo, maximum=hi)
    for res, col, rad in ((source, "grey30", 0.18), (sink, "skyblue", 0.10)):
        if not res:
            continue
        ssel = "+".join(str(r) for r in res)
        cmd.show("sticks", f"pdz3 and chain A and resi {ssel} and not hydro "
                           "and not name N+C+O")
        cmd.color(col, f"pdz3 and chain A and resi {ssel}")
        cmd.set("stick_radius", rad, f"pdz3 and chain A and resi {ssel}")
    cmd.ray(W, H)
    cmd.png(os.path.join(FIG, out), dpi=400)
    print(f"  {out}")


def main():
    d = json.load(open(os.path.join(FIG, "fig7_alpha3.json")))
    setup()
    n = len(d["rank_calc"])
    for key, out in (("rank_calc", "fig7_map_calc.png"),
                     ("rank_exp", "fig7_map_exp.png"),
                     ("rank_buried", "fig7_map_buried.png")):
        draw({int(k): v for k, v in d[key].items()}, 1, n, out,
             d["source"], d["sink"])


main()
