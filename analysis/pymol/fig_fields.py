"""構造の上に場を描く ── 図 2A（時間発展）と図 8（定常）の素材（2026-11-22、user の指示）。

`analysis/fields_for_pymol.py` が書いた `figures/fields.json` を読み、**図 1A と同じカメラ**で
（同じ JSON に保存してある `view` をそのまま入れる）1 枚ずつレイトレースする。

  figures/fig2A_heat_<i>.png   λ₂t の 4 時刻の熱分布
  figures/fig8A_current.png     定常のノード電流 I_m
  figures/fig8A_plain.png       経路を重ねるための無着色のカートゥーン

**色は B-factor 欄に値を入れて `spectrum b` で付ける**（PyMOL の標準的なやり方）。
熱は値域が 3 桁またぐので log10 を入れ、下限で切る。

実行: pymol -cq analysis/pymol/fig_fields.py
"""
import json
import math
import os

from pymol import cmd

ROOT = os.environ.get("PLMATD_ROOT", os.getcwd())
assert os.path.isfile(os.path.join(ROOT, "data/pdb/1be9.pdb")), f"root が違う: {ROOT}"
FIG = os.path.join(ROOT, "figures")
# 図 1A と同じ縦横比（1800:1500）にしておく。相対座標をそのまま使い回すため
W, H = 1200, 1000
LOG_FLOOR = -4.0        # log10 T の下限（これ以下は「まだ届いていない」扱い）


def setup():
    cmd.reinitialize()
    cmd.load(os.path.join(ROOT, "data/pdb/1be9.pdb"), "pdz3")
    cmd.hide("everything")
    cmd.show("cartoon", "pdz3 and chain A and polymer")
    cmd.show("sticks", "pdz3 and chain B and polymer and not hydro")
    cmd.color("grey70", "pdz3 and chain B")
    cmd.set("stick_radius", 0.12, "pdz3 and chain B")
    cmd.set("cartoon_transparency", 0.0, "pdz3 and chain A")
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("antialias", 2)
    cmd.set("ray_shadows", 0)
    cmd.set("specular", 0.10)
    cmd.set("depth_cue", 0)
    cmd.set("ambient", 0.40)
    cmd.set("orthoscopic", 1)
    cmd.set("field_of_view", 20.0)
    view = json.load(open(os.path.join(FIG, "fig1A_labels.json")))["view"]
    cmd.set_view(view)


def paint(values, lo, hi, palette):
    """残基番号 → 値 を B-factor に入れて色を付ける。"""
    cmd.alter("pdz3 and chain A", "b=0.0")
    for resi, v in values.items():
        cmd.alter(f"pdz3 and chain A and resi {resi}", f"b={float(v)}")
    cmd.sort()
    cmd.spectrum("b", palette, "pdz3 and chain A and polymer",
                 minimum=lo, maximum=hi)


def main():
    f = json.load(open(os.path.join(FIG, "fields.json")))
    setup()

    # --- 時間発展 ---
    for k, lt in enumerate(f["times"]):
        T = f["heat"][f"{lt:g}"]
        logs = {r: max(LOG_FLOOR, math.log10(max(v, 1e-300)))
                for r, v in T.items()}
        paint(logs, LOG_FLOOR, 0.0, "grey80_yellow_orange_red")
        cmd.ray(W, H)
        cmd.png(os.path.join(FIG, f"fig2A_heat_{k}.png"), dpi=400)
        print(f"  λ₂t = {lt:g} → fig2A_heat_{k}.png")

    # --- 定常のノード電流 ---
    I = f["current"]
    # ソースとシンクは注入分を数えるので色の上限を決めさせない（S1 付録のとおり）
    inner = [v for r, v in I.items()
             if int(r) not in (f["source"], f["target"])]
    paint(I, 0.0, max(inner), "grey80_yellow_red")
    cmd.ray(W, H)
    cmd.png(os.path.join(FIG, "fig8A_current.png"), dpi=400)
    print("  ノード電流 → fig8A_current.png")

    # --- 経路を重ねるための無着色 ---
    cmd.color("grey85", "pdz3 and chain A")
    cmd.set("cartoon_transparency", 0.45, "pdz3 and chain A")
    cmd.ray(W, H)
    cmd.png(os.path.join(FIG, "fig8A_plain.png"), dpi=400)
    print("  無着色 → fig8A_plain.png")


main()
