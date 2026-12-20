#!/bin/sh
# 投稿用の図を作る（2026-11-22）。PLOS の規程:
#   TIFF か EPS／幅 789–2250 px（2.63–7.5 in）／高さ 2625 px 以下／10 MB 以下／
#   300–600 dpi／RGB か grayscale／LZW 圧縮／ファイル名は Fig1.tif 形式。
# 入力は figures/FigN.pdf（ベクタ。PyMOL のパネルだけがその中のラスタ）。
# 出力は paper/submission/FigN.tif。S1 Appendix の図は付録 PDF に埋まっているので作らない。
set -e
cd "$(dirname "$0")/.."
OUT=paper/submission
mkdir -p "$OUT"
DPI=${PLMATD_FIG_DPI:-300}
MAXW=2250
for f in figures/Fig[0-9].pdf figures/Fig[0-9][0-9].pdf; do
  [ -e "$f" ] || continue
  n=$(basename "$f" .pdf)
  gs -q -dNOPAUSE -dBATCH -dSAFER -sDEVICE=tiff24nc -sCompression=lzw \
     -r"$DPI" -dTextAlphaBits=4 -dGraphicsAlphaBits=4 \
     -sOutputFile="$OUT/$n.tif" "$f"
  w=$(magick identify -format '%w' "$OUT/$n.tif")
  if [ "$w" -gt "$MAXW" ]; then
    magick "$OUT/$n.tif" -resize "${MAXW}x" -compress lzw "$OUT/$n.tif"
  fi
  magick identify -format "$n  %wx%h px  %[resolution.x] dpi  %b\n" "$OUT/$n.tif"
done
