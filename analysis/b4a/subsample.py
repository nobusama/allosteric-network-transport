"""焦点 FASTA を N 本に無作為抽出する（焦点配列は必ず 1 本目に残す）。

    python3 -I subsample.py <in.fasta> <N> <seed> <out.fasta>
"""
import random
import sys

inp, n, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
recs = []
with open(inp) as fh:
    name = None
    for line in fh:
        if line.startswith(">"):
            name = line.strip()
        else:
            recs.append((name, line.strip()))
focus, rest = recs[0], recs[1:]
rng = random.Random(seed)
keep = rest if len(rest) <= n - 1 else rng.sample(rest, n - 1)
with open(out, "w") as fh:
    for nm, s in [focus] + keep:
        fh.write(f"{nm}\n{s}\n")
print(f"{len(recs)} → {len(keep) + 1} 本（seed {seed}）")
