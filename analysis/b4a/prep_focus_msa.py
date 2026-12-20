"""Pfam の full alignment（Stockholm.gz）を plmc の焦点モード用 FASTA にする。

    python3 -I prep_focus_msa.py <stockholm.gz> <FOCUS_ID/start-end> <out.fasta> <out.cols.tsv>

plmc の README の注意に従い、**焦点配列で非ギャップの列だけ**を残す
（焦点モードでは他の列が入っていると出力の番号がずれる）。
配列のフィルタは EVcouplings の既定に合わせる: 焦点列の被覆率 < 50% の配列を落とす。
列は落とさない（落とすと評価残基が黙って消えるため）。列ごとの占有率は別ファイルに出す。
"""
import gzip
import sys

stock, focus_id, out_fa, out_cols = sys.argv[1:5]
MIN_SEQ_COV = 0.50

# --- pass 1: 焦点配列の行を見つけ、残す列を決める ---
focus_row = None
with gzip.open(stock, "rt") as fh:
    for line in fh:
        if line.startswith("#") or line.startswith("//") or not line.strip():
            continue
        name, seq = line.split(None, 1)
        if name == focus_id:
            focus_row = seq.strip()
            break
assert focus_row is not None, f"焦点配列が見つかりません: {focus_id}"

cols = [i for i, c in enumerate(focus_row) if c.isalpha()]
start = int(focus_id.split("/")[1].split("-")[0])
focus_seq = "".join(focus_row[i].upper() for i in cols)
print(f"焦点 {focus_id}: アラインメント幅 {len(focus_row)} → 焦点列 {len(cols)}")
print(f"  残基番号 {start}–{start + len(cols) - 1} / 配列 {focus_seq}")

# --- pass 2: 全配列を列で切り出す ---
occ = [0] * len(cols)
n_in = n_out = 0
with gzip.open(stock, "rt") as fh, open(out_fa, "w") as out:
    out.write(f">{focus_id}\n{focus_seq}\n")
    for line in fh:
        if line.startswith("#") or line.startswith("//") or not line.strip():
            continue
        name, seq = line.split(None, 1)
        if name == focus_id:
            continue
        n_in += 1
        row = seq.strip()
        s = "".join(row[i] if i < len(row) else "-" for i in cols)
        s = s.replace(".", "-").upper()
        ncov = sum(1 for c in s if c != "-")
        if ncov < MIN_SEQ_COV * len(cols):
            continue
        n_out += 1
        for k, c in enumerate(s):
            if c != "-":
                occ[k] += 1
        out.write(f">{name}\n{s}\n")

n_tot = n_out + 1
with open(out_cols, "w") as fh:
    fh.write("resnum\taa\toccupancy\n")
    for k, c in enumerate(cols):
        fh.write(f"{start + k}\t{focus_seq[k]}\t{(occ[k] + 1) / n_tot:.4f}\n")
lo = sum(1 for o in occ if (o + 1) / n_tot < 0.70)
print(f"配列 {n_in + 1} → {n_tot}（焦点列の被覆 < {MIN_SEQ_COV:.0%} を除外）")
print(f"占有率 < 70% の列: {lo} / {len(cols)}")
