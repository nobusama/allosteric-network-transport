"""Fig 1A ── 1BE9（PSD95-PDZ3 ＋ CRIPT ペプチド）の 3 次元図を描く。

PyMOL のラベルは重なりやすく書体も本文と揃わないので、**ここでは図だけを描き、
ラベルの位置（画像内の相対座標）を JSON に書き出す**。文字は matplotlib 側
（`analysis/figures_p1.py: fig1`）で本文と同じ書体で打つ。

実行:  pymol -cq analysis/pymol/fig1a_structure.py
出力:  figures/fig1A_structure.png, figures/fig1A_labels.json
"""
import json
import math
import os

from pymol import cmd

# pymol -cq で走らせると __file__ が通らないので、作業ディレクトリ（= リポジトリ root）を使う。
ROOT = os.environ.get("PLMATD_ROOT", os.getcwd())
assert os.path.isfile(os.path.join(ROOT, "data/pdb/1be9.pdb")), f"root が違う: {ROOT}"
PNG = os.path.join(ROOT, "figures", "fig1A_structure.png")
JSON = os.path.join(ROOT, "figures", "fig1A_labels.json")
W, H = 1800, 1500
SOURCE = 372
NAMED = {327: 1, 325: 1, 341: 3, 347: 4, 353: 5}
OFF = 392

cmd.reinitialize()
cmd.load(os.path.join(ROOT, "data/pdb/1be9.pdb"), "pdz3")
cmd.hide("everything")

cmd.show("cartoon", "pdz3 and chain A and polymer")
cmd.color("grey80", "pdz3 and chain A")
cmd.set("cartoon_transparency", 0.2, "pdz3 and chain A")
cmd.show("sticks", "pdz3 and chain B and polymer and not hydro")
cmd.color("deepteal", "pdz3 and chain B")
cmd.set("stick_radius", 0.15, "pdz3 and chain B")

# 側鎖は球で見せる（2026-11-22、user: 「側鎖は sphere model の方がいい」）。
# ATD 2005 が加熱したのは His372 の側鎖なので、そこが塊として見える方が合う。
cmd.select("src", f"pdz3 and chain A and resi {SOURCE}")
cmd.show("spheres", "src and not hydro and not name N+C+O")
cmd.color("firebrick", "src")
cmd.set("sphere_scale", 0.62, "src")

sel = "+".join(str(r) for r in NAMED)
cmd.select("arr", f"pdz3 and chain A and resi {sel}")
cmd.show("spheres", "arr and not hydro and not name N+C+O")
cmd.color("tv_orange", "arr")
cmd.set("sphere_scale", 0.62, "arr")

cmd.select("off", f"pdz3 and chain A and resi {OFF}")
cmd.show("spheres", "off and not hydro and not name N+C+O")
cmd.color("slate", "off")
cmd.set("sphere_scale", 0.62, "off")

cmd.bg_color("white")
cmd.set("ray_opaque_background", 1)
cmd.set("antialias", 2)
cmd.set("ray_shadows", 0)
cmd.set("specular", 0.12)
cmd.set("depth_cue", 0)
cmd.set("ambient", 0.38)
cmd.set("orthoscopic", 1)
cmd.set("field_of_view", 20.0)

# 向きは ATD 2005 の Figure 4 に合わせる（2026-11-22、user の指示）。
# あちらは全原子のワイヤフレームで、**公表経路が画面の中でほぼ縦に伸び、His76（= H372）が下**
# という向きだった。同じ条件を幾何で定義して再現する:
#   画面の縦軸 = 経路 6 残基の第 1 主成分（H372 が下に来る向き）
#   画面の横軸 = 第 2 主成分、奥行き = その外積
# こうすると経路が最大限に画面内に寝るので、2005 年の図と同じものが同じ配置で見える。
# （以前の「配位子を水平に置く PDZ の標準的な見せ方」はこの下に残してある）
import numpy as _np

_path = [SOURCE] + list(NAMED)
_cen = []
for _r in _path:
    _m = cmd.get_model(f"pdz3 and chain A and resi {_r} and not hydro and not name N+C+O")
    _cen.append(_np.mean([a.coord for a in _m.atom], axis=0))
_cen = _np.array(_cen)
_u, _s, _vt = _np.linalg.svd(_cen - _cen.mean(axis=0), full_matrices=False)
_ey = _vt[0] / _np.linalg.norm(_vt[0])            # 経路の方向 → 画面の縦
if float((_cen[0] - _cen.mean(axis=0)) @ _ey) > 0:
    _ey = -_ey                                     # H372（_path[0]）を下に
_ex = _vt[1] - (_vt[1] @ _ey) * _ey
_ex /= _np.linalg.norm(_ex)
_ez = _np.cross(_ex, _ey)

_v = list(cmd.get_view())
for _k in range(3):                                # 列が画面の軸（列優先）
    _v[3 * _k + 0] = float(_ex[_k])
    _v[3 * _k + 1] = float(_ey[_k])
    _v[3 * _k + 2] = float(_ez[_k])
cmd.set_view(_v)
# 経路の縦はそのままに、画面の縦軸まわりに 90° 回す（2026-11-22、user の指示）。
# 主成分だけで決めた向きは経路を真横から見る保証がないので、奥行きに畳まれていた側を出す。
cmd.turn("y", 270)
cmd.zoom("pdz3 and polymer", 1.0)

view = cmd.get_view()
R = view[0:9]
cam = view[9:12]          # カメラ空間での平行移動（z は距離）
org = view[12:15]         # 回転の原点（モデル座標）
dist = abs(cam[2])
h_world = 2.0 * dist * math.tan(math.radians(view[17] if view[17] > 0 else 20.0) / 2.0)
w_world = h_world * (W / H)


def project(xyz):
    """モデル座標 → 画像内の相対座標 (0–1, 左上原点)。正射影なので線形。

    get_view() の最初の 9 要素は列優先なので転置して掛ける（両方を描いて
    図の上で確かめた。転置しない向きだと His372 と Tyr392 が別の場所に落ちる）。
    """
    v = [xyz[i] - org[i] for i in range(3)]
    xc = R[0] * v[0] + R[3] * v[1] + R[6] * v[2] + cam[0]
    yc = R[1] * v[0] + R[4] * v[1] + R[7] * v[2] + cam[1]
    return (0.5 + xc / w_world, 0.5 - yc / h_world)


labels = []
for resi, kind in [(SOURCE, "source")] + [(r, "named") for r in NAMED] + [(OFF, "off")]:
    xyz = cmd.get_atom_coords(f"pdz3 and chain A and resi {resi} and name CB") \
        if cmd.count_atoms(f"pdz3 and chain A and resi {resi} and name CB") \
        else cmd.get_atom_coords(f"pdz3 and chain A and resi {resi} and name CA")
    x, y = project(xyz)
    labels.append({"resi": resi, "kind": kind, "x": x, "y": y,
                   "rank": NAMED.get(resi)})

# 配位子の位置も（「リガンド」と書くため）
lig = cmd.centerofmass("pdz3 and chain B and polymer")
lx, ly = project(lig)
labels.append({"resi": None, "kind": "ligand", "x": lx, "y": ly, "rank": None})

# 全残基の側鎖重心も同じカメラで投影して書き出す（図 1B の配置に使う。
# A と B を同じ向きで並べるため）。
allxyz = {}
model = cmd.get_model("pdz3 and chain A and polymer and not hydro and not name N+C+O")
by_resi = {}
for at in model.atom:
    by_resi.setdefault(int(at.resi), []).append(at.coord)
for resi, coords in by_resi.items():
    c = [sum(v[i] for v in coords) / len(coords) for i in range(3)]
    x, y = project(c)
    allxyz[str(resi)] = [x, y]

cmd.ray(W, H)
cmd.png(PNG, dpi=450)
with open(JSON, "w") as fh:
    json.dump({"width": W, "height": H, "view": list(view),
               "labels": labels, "residues": allxyz}, fh, indent=1)
print(f"wrote {PNG} and {JSON}")
