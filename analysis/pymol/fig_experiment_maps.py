"""図 6 の下段 ── 実験と計算を構造の上に並べる（2026-11-22、外部査読の提案）。

**どの残基で予測と実験が一致し、どこで外れているのかを示す必要がある。**
相関図だけでは構造的な解釈ができないので、**測定された残基だけ**を球で出し、
実験値・計算値・その食い違いを同じ視点で 3 枚並べる。

**単位の違う量を同じ色スケールに載せない** ── 実験の ΔΔΔG（kcal/mol）と定常電位 φ は
物理的な意味が違うので、**測定された残基の中での順位**に直してから着色する
。食い違いの図だけは順位の差なので発散配色にする。

入力: figures/fig6A_ligand_axis.json（`analysis/figure_experiments.py` が書く）
出力: figures/fig6A_map_exp.png / fig6A_map_model.png / fig6A_map_diff.png
実行: pymol -cq analysis/pymol/fig_experiment_maps.py   （図のスクリプトが自分で呼ぶ）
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


def draw(values, lo, hi, palette, out, sources):
    """測定された残基だけ球にして値で着色。ソースは別色の輪郭で示す。"""
    cmd.hide("spheres", "pdz3")
    cmd.alter("pdz3 and chain A", "b=0.0")
    sel = "+".join(str(r) for r in values)
    cmd.show("spheres", f"pdz3 and chain A and resi {sel} and not hydro "
                        "and not name N+C+O")
    cmd.set("sphere_scale", 0.60, f"pdz3 and chain A and resi {sel}")
    for r, v in values.items():
        cmd.alter(f"pdz3 and chain A and resi {r}", f"b={float(v)}")
    cmd.sort()
    cmd.spectrum("b", palette, f"pdz3 and chain A and resi {sel}",
                 minimum=lo, maximum=hi)
    if sources:
        ssel = "+".join(str(r) for r in sources)
        cmd.show("sticks", f"pdz3 and chain A and resi {ssel} and not hydro "
                           "and not name N+C+O")
        cmd.color("grey40", f"pdz3 and chain A and resi {ssel}")
        cmd.set("stick_radius", 0.16, f"pdz3 and chain A and resi {ssel}")
    cmd.ray(W, H)
    cmd.png(os.path.join(FIG, out), dpi=400)
    print(f"  {out}")


def main():
    d = json.load(open(os.path.join(FIG, "fig6A_ligand_axis.json")))
    setup()
    n = len(d["rank_exp"])
    draw({int(k): v for k, v in d["rank_exp"].items()}, 1, n,
         "grey80_yellow_red", "fig6A_map_exp.png", d["source"])
    draw({int(k): v for k, v in d["rank_model"].items()}, 1, n,
         "grey80_yellow_red", "fig6A_map_model.png", d["source"])
    m = max(abs(v) for v in d["rank_diff"].values())
    draw({int(k): v for k, v in d["rank_diff"].items()}, -m, m,
         "blue_white_red", "fig6A_map_diff.png", d["source"])


main()
