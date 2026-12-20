# Fig 1A ── 1BE9 (PSD95-PDZ3 + CRIPT peptide) の 3 次元図。
# ATD 2005 が加熱した His372 と、公表された到達順序の 5 残基、経路外の Tyr392 を示す。
# 出力: figures/fig1A_structure.png（レイトレース、白背景）
# 実行: pymol -cq analysis/pymol/fig1a_structure.pml

load data/pdb/1be9.pdb, pdz3
hide everything

# ---- 本体と配位子 ----
show cartoon, pdz3 and chain A and polymer
color grey80, pdz3 and chain A
set cartoon_transparency, 0.25, pdz3 and chain A
show sticks, pdz3 and chain B and polymer
color palecyan, pdz3 and chain B
set stick_radius, 0.16, pdz3 and chain B

# ---- 加熱した残基 ----
select src, pdz3 and chain A and resi 372
show sticks, src and not hydro
color firebrick, src
set stick_radius, 0.22, src
show spheres, src and name CA
set sphere_scale, 0.30, src and name CA
color firebrick, src and name CA

# ---- 公表された到達順序の 5 残基 ----
select arr, pdz3 and chain A and resi 327+325+341+347+353
show sticks, arr and not hydro
color tv_orange, arr
set stick_radius, 0.18, arr
show spheres, arr and name CA
set sphere_scale, 0.26, arr and name CA

# ---- 経路外の対照 ----
select off, pdz3 and chain A and resi 392
show sticks, off and not hydro
color slate, off
set stick_radius, 0.18, off
show spheres, off and name CA
set sphere_scale, 0.26, off and name CA

# ---- ラベル（公表順序を括弧で付ける）----
set label_size, 15
set label_font_id, 7
set label_position, (1.6, 1.2, 1.6)
set label_color, firebrick, src and name CA
label src and name CA, "His372  heated"
set label_color, tv_orange, arr and name CA
label pdz3 and chain A and resi 327 and name CA, "Ile327  (1)"
label pdz3 and chain A and resi 325 and name CA, "Phe325  (1)"
label pdz3 and chain A and resi 341 and name CA, "Ile341  (3)"
label pdz3 and chain A and resi 347 and name CA, "Ala347  (4)"
label pdz3 and chain A and resi 353 and name CA, "Leu353  (5)"
set label_color, slate, off and name CA
label off and name CA, "Tyr392  off route"

# ---- 見せ方 ----
bg_color white
set ray_opaque_background, 1
set antialias, 2
set ray_trace_mode, 0
set ray_shadows, 0
set specular, 0.15
set depth_cue, 0
set ambient, 0.35
orient pdz3 and chain A and polymer
turn x, -10
zoom pdz3 and chain A, 2.5
ray 1800, 1500
png figures/fig1A_structure.png, dpi=450
