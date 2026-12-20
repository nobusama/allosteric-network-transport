# PyMOL の図

図 1A（1BE9 の 3 次元図）だけは PyMOL で描く。

```
pymol -cq analysis/pymol/fig1a_structure.py     # 要: pymol（homebrew）
python analysis/figures_p1.py                   # 図 1 に取り込む
```

- `fig1a_structure.py` が `figures/fig1A_structure.png`（1800×1500、レイトレース）と
  `figures/fig1A_labels.json`（ラベル位置＝画像内の相対座標）を書く。
- **文字は PyMOL では打たない。** 重なりやすく書体も本文と揃わないので、投影した座標だけを
  渡し、`analysis/figures_p1.py: fig1` が matplotlib で本文と同じ書体で打つ。
- 投影は正射影（`set orthoscopic, 1`）。`get_view()` の回転行列は列優先なので転置して掛ける。
- `fig1a_structure.pml` は最初に書いた PyMOL のラベル付き版（参考。現行の経路は .py の方）。

## 構造の上に場を描く（図 2A・図 7）

```
python analysis/fields_for_pymol.py          # figures/fields.json（熱・電流・経路）
pymol -cq analysis/pymol/fig_fields.py       # 4 時刻の熱 + 電流 + 無着色の 6 枚
python analysis/figures_p1.py                # 図 2 と図 7 に取り込む
```

- カメラは図 1A と同じものを `fig1A_labels.json` の `view` から読んで `set_view` する。
  **画像の縦横比も 1800:1500 に合わせてある**（相対座標をそのまま使い回すため）。
- 色は B-factor 欄に値を入れて `spectrum b`。熱は値域が 3 桁またぐので log10 を入れ、
  10⁻⁴ で切る。
- 図 7B の経路は PyMOL では描かず、投影した側鎖重心の座標の上に matplotlib で引く。
