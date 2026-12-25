# allosteric-network-transport

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25439032.svg)](https://doi.org/10.5281/zenodo.25439032)
[![arXiv](https://img.shields.io/badge/arXiv-2612.25498-b31b1b.svg)](https://arxiv.org/abs/2612.25498)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Graph Laplacian transport on residue networks inferred from a protein language
model, with the structural and force-field networks they are compared against.

This is the companion code for

> Nobuyuki Ota, *Allosteric pathways revisited: conduction without a dominant
> path*, [arXiv:2612.25498](https://arxiv.org/abs/2612.25498)
> ([doi:10.48550/arXiv.2612.25498](https://doi.org/10.48550/arXiv.2612.25498))

and it does two things. It builds a residue network, from a protein language
model, from structural contacts, or from force-field interaction energies, and
it solves transport on that network: the transient spread `exp(-tL)`, the
stationary potential `L+b`, the current on each edge and in each residue, the
effective resistance between two sites, and a decomposition of the flow into
routes.

The network read from a language model needs only a sequence, so the
calculation can be run on a protein with no experimental structure. `quickstart.py`
does exactly that.

![Stationary current and the widest routes through PDZ3](figures/Fig6.png)

*What the calculation produces, for the domain in the paper. **A**: the
stationary current through each residue, from His372 towards Ile341. **B**: the
five widest routes between them. The flow occupies a region rather than a line
— the widest single route carries 16.2% of the current, the five widest 40.0%,
and half of it needs nine routes. The network here is read from the language
model alone; no structure entered the calculation, and the structure is drawn
only to place the result.*

## Quickstart: your own protein, from its sequence

```bash
python quickstart.py --fasta my_protein.fasta --source 42
python quickstart.py --sequence MKVLYAGHRTPIDEQNSWF --source 4 --targets 10,17
```

The FASTA file is your own and holds one sequence; a sequence given on the
command line is the one-letter sequence itself, with nothing standing in for
the rest of it.

`--source` is where the perturbation is injected and `--targets`, if you give
any, are where the flow is decomposed into routes. Both are **1-based positions
in the sequence you supply**, not PDB residue numbers. `--offset` prints the
output in a structure's numbering instead: the PDZ3 construct used in the paper
begins at residue 301, so `--offset 300` reports position 72 as His372. Several
positions may be passed to either, comma separated, and a position may not be
repeated.

What is written to `out/`:

| file | contents |
|---|---|
| `transport.tsv` | per residue: arrival time, stationary potential `phi`, node current `I_m` |
| `routes.tsv` | source-to-target routes and the share of the current each carries (only with `--targets`) |

`transport.tsv` is always computed against the uniform reference, so its `phi`
and `I_m` are the field of the source against every residue at once, whatever
`--targets` says. Only `routes.tsv` and the transmission `1/R` use the targets
as the sink.

The run also prints the residues reached first, the residues the stationary flow
passes through most, and, with `--targets`, the transmission `1/R` from the
source set to the target set. Shares are fractions of the current injected at
the source. A route can pass through one target and end at another. Each
target absorbs its prescribed share. Extraction can stop early at the
minimum flow per route or the maximum number of routes. The output reports
the fraction of injected current covered by the extracted routes.

A target with no path to the source has infinite resistance and no route. That
case is named in the output and the target is dropped from the decomposition,
and the remaining targets share the withdrawal equally. If the remaining
injection and withdrawal do not balance in every connected component,
the command exits with an error after writing the uniform-reference
table. It skips route extraction for that infeasible request.

To check the installation against a published number, run the domain from the
paper:

```bash
python quickstart.py --source 72 --offset 300 --targets 41 --sequence \
  FLGEEDIPREPRRIVIHRGSTGLGFNIIGGEDGEGIFISFILAGGPADLSGELRKGDQILSVNGVDLRNASHEQAAIALKNAGQTVTIIAQYKPEEYSRFEANSRVNSSGRIVTN
```

The widest route from His372 to Ile341 should carry 16.2% of the current, the
five widest 40.0%, and half the flow should need nine routes. Those are the
values in Fig 6 of the paper, for the language-model network at 6.0 A.

The network is built from one forward pass per single-residue substitution,
`20L` of them, and one reference sequence per batch: for a 115-residue domain
that is 2,300 substitutions and 2,444 sequences in 144 batches of 16. **No GPU is required.** On one laptop CPU the measured cost
was 26 s at 40 residues, 55 s at 60 and 109 s at 84, which is superlinear in the
length and extrapolates to roughly three minutes at 115; the first run also
downloads the weights, which can take longer than the calculation itself. The
result is cached under `cache/W`, keyed by the sequence, so a second run on the
same protein is instant.

### What a run looks like

```
[config] frozen configuration aba9abdf
[graph] 115 residues, 267 edges (2.32 per residue)

Source: H372

First 15 residues reached (dimensionless time lambda_2 t):
       A376  0.001
       N326  0.001
       I336  0.001
       ...

Top 15 residues by node current I_m (where the stationary flow passes):
       A376  I_m = 0.2041   phi = 0.02032
       I328  I_m = 0.2014   phi = 0.01874
       I327  I_m = 0.1943   phi = 0.0138
       ...

Flow from H372 to I341: transmission 1/R = 9.17
95 routes were extracted; the widest carry:
   1.  16.2%  H372 -> I327 -> I341
   2.   7.8%  H372 -> D332 -> G329 -> I341
   3.   7.4%  H372 -> I328 -> F337 -> I341
   4.   4.7%  H372 -> N326 -> I338 -> I341
   5.   4.0%  H372 -> A376 -> I327 -> I338 -> I341
   half of the flow needs 9 route(s)
   the 95 routes account for 99.9% of the current injected at the source

wrote out/routes.tsv
wrote out/transport.tsv
```

The three residues the stationary flow passes through most — A376, I328, I327 —
are all among the six the perturbation reaches first, which is not something the
calculation imposes: the arrival order comes from `exp(-tL)` and the currents
from `L+b`, and the two are read from the same network but by different means.

### Three things to know before reading the output

**The scores are substitution responses, not interaction energies.** They
measure how the model's predictions change when a residue is substituted.
Everything computed from them — potentials, currents, resistances — is a
property of a weighted graph, and not a measurement of molecular energy flux.

**Match the source to the perturbation you are asking about.** A perturbation
a cell delivers, such as a ligand binding across an interface, is a set of
residues, and for that question the whole interface goes to `--source`; a point
mutation or a heated side chain is one residue, and for that question one
residue is right. In the domain studied in the paper the agreement with
measured coupling free energies held up for the ligand-contacting source and
reversed for a single buried residue — but those two comparisons also used
different graphs and different experiments, so they do not isolate the source,
and nothing here says which choice will agree with experiment in another
protein.

**Expect a conducting region, not a pathway.** In the domain studied in the
paper the arrival order depended more on which residues are connected than on
the weights placed on those edges, and the stationary flow spread over a
connected region: across the contact-threshold grid the largest single route
carried 6.3–12.6% of it on the contact graph and 9.7–17.4% on the
language-model graph, and half the flow needed 8 to 17 routes. How concentrated
the flow is in another protein is not something this domain settles.

### The one number inherited from the paper

`--density` sets how many edges per residue are kept, and its default is
`267/115`, the edge count of the PDZ3 contact graph at 6.0 Å divided by its
length. That is a choice carried over from the paper, not a property of your
protein. Vary it if you want to know whether a result depends on it; the paper
reports the whole contact-threshold grid for the same reason.

## Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[model,dev]"
```

The `model` extra pulls in `esm` and `torch`, which are needed only to build a
network from a language model; `pip install -e .` alone is enough for the rest
of the library. Tested with `esm` 3.5.0 and `torch` 2.15.0.

Python 3.11 or newer. The ESM Cambrian weights used here (`esmc-300m`,
`esmc-600m`) are **ungated**: no Hugging Face token and no Forge API key are
needed, and they are fetched on first use. The Jacobian is built by finite
differences rather than autograd, and in float32 — in bfloat16 the weakest
long-range couplings round away.

## What is in the repository

| path | contents |
|---|---|
| `plmatd/` | the library: graph transport, the three network sources, null models, evaluation |
| `analysis/` | one script per result in the paper; each prints the numbers it reports. Only the analyses the paper reports are here; the comments are still in Japanese |
| `config/frozen.json` | the frozen configuration, hash `aba9abdff5653fcc` |
| `tests/` | unit tests for the transport readouts, and regression tests for the disconnected-graph and multi-terminal cases (`pytest`) |
| `figures/` | the figures of the paper, as `analysis/figures_p1.py` draws them |
| `quickstart.py` | the entry point above |

### The frozen configuration

`config/frozen.json` holds the settings the paper's analyses were run with,
frozen on 2026-11-21, before the main results were read. Most scripts read it
through `plmatd.config.load_frozen`; a few build the same values as a `Config`
literal instead, so the file records the settings rather than enforcing them.
Three honest notes travel with it. The search space recorded in that file was **never run**: the
defaults written down on the first day were used throughout, so no selection
entered the configuration, but neither can it be claimed to be optimal. And the
contact threshold is deliberately **not** frozen — an independent experimental
dataset did not discriminate between candidate values, so the paper reports the
whole grid, 5.50 / 5.75 / 6.00 / 6.50 / 7.00 Å, as a declared sensitivity axis.
Figures that need a single value use 6.00 Å, which is a display choice. And the
`readout` field is the dataclass default, not a decision: the paper reports
several readouts, and the pass criteria are fixed to the conduit score.

### Data are not redistributed

The structures, deep mutational scans and double-mutant cycles the paper scores
against are third-party depositions, and none of them are included here. The
scripts under `analysis/` expect them under `data/`; the Methods section of the
paper names every source with its accession or DOI. Until each item's terms have
been checked, this release ships code only, with one exception: the force-field
network of the domain in the paper, which is our own output, is included under
`data/pdz3/energy/` with its own README, because preparing it needs OpenMM and
PDBFixer and it is not reproducible bit for bit.

Because of that, `quickstart.py` runs out of the box but the scripts under
`analysis/` do not. `data/README.md` lists the depositions each one needs and
where to get them, and the third-party data are not the only thing missing:
these are the working scripts of the study rather than a pipeline, so several
also expect a cached Jacobian under `cache/J`, a particular device, or an
intermediate file written by an earlier run. One of them, the null-model
summary Fig 4 is drawn from, has no generator in this release at all. Each
script prints the numbers it reports, and that record is what they are here
for; re-running them end to end on another machine is not something this
release provides.

## Citation

```bibtex
@article{Ota2026,
  author  = {Ota, Nobuyuki},
  title   = {Allosteric pathways revisited: conduction without a dominant path},
  journal = {arXiv},
  year    = {2026},
  doi     = {10.48550/arXiv.2612.25498}
}
```

To cite the software itself, use the archived release:

```bibtex
@software{Ota2026code,
  author  = {Ota, Nobuyuki},
  title   = {allosteric-network-transport: graph Laplacian transport on
             residue networks inferred from a protein language model},
  year    = {2026},
  version = {v1.0.0},
  doi     = {10.5281/zenodo.25439033},
  url     = {https://doi.org/10.5281/zenodo.25439033}
}
```

`10.5281/zenodo.25439033` is the archived `v1.0.0`, the version the paper's
numbers were produced with, and is the one to cite for a calculation.
`10.5281/zenodo.25439032` resolves to whichever release is newest.

It revisits anisotropic thermal diffusion (Ota & Agard, *J. Mol. Biol.* **351**,
345–354, 2005), which asked the same question with non-equilibrium molecular
dynamics. The approach here combines residue networks inferred from ESM-C with
graph Laplacian theory to investigate the propagation of perturbations through
proteins, providing a computational framework for studying allosteric
communication from sequence alone.

## The post-hoc comparison on the distal-helix axis

Six scripts added after the frozen analyses were complete. The paper reports the first five
as exploratory; the sixth only aggregates the force-field graph. Each takes the contact
threshold from `PLMATD_STRUCT`, one of `sc5.5`, `sc5.75`, `sc6.0`, `sc6.5`, `sc7.0`, and
writes to standard output. The logs under `data/pdz3/` are those outputs, one block per
threshold. Each log's header records **the commit of the code that produced it**, which is
necessarily earlier than the commit that adds the log itself.

| Script | What it computes | Log |
|---|---|---|
| `analysis/diag_alpha3_plmw.py` | Four graphs on the axis: stationary potential and node current against each measured binding term | `data/pdz3/alpha3_plmw/four_networks_grid_2026-12-25.log` |
| `analysis/diag_alpha3_plmw_nulls.py` | Weight shuffling and degree-preserving rewiring, `PLMATD_R` draws, default 200. The rewiring is restricted to the pairs the graph itself is built on | `.../nulls_2026-12-25.log` |
| `analysis/diag_alpha3_two_graphs.py` | Both potentials in one model, and a paired bootstrap of the difference, `PLMATD_B` draws, default 2000 | `.../two_graphs_2026-12-25.log` |
| `analysis/diag_alpha3_exclusion.py` | Whether the sequence-neighbour exclusion on the contact graph changes the result, including injection renormalised over the connected source residues | `.../exclusion_sensitivity_2026-12-25.log` |
| `analysis/diag_electrostatic_connectivity.py` | Why the unscreened electrostatic graph reaches nothing once its density is matched | `data/pdz3/energy/diag_connectivity_2026-12-25.log` |
| `analysis/diag_forcefield_edge_stats.py` | The four descriptive figures quoted for the force-field graph | `data/pdz3/energy/diag_forcefield_edge_stats_2026-12-25.log` |

`paper/S2_table.csv` is the eighty-cell table published with the paper, parsed from the
first log. The nulls in the paper's table are the stationary potential's; the node
current's are in `nulls_2026-12-25.log`.

Randomisation draws from `default_rng([20261225, threshold, null_id])`, so adding an
analysis, or changing the order they run in, does not move the numbers.

## Running them

**Three of the scripts read a cached Jacobian and raise `FileNotFoundError` if it is not
there**: `diag_alpha3_plmw.py`, `diag_alpha3_plmw_nulls.py` and
`diag_alpha3_two_graphs.py`. The other three use only the structure or the frozen
force-field matrix.

**The device name is part of the cache's filename**, so the name the cache is written under
and the name the scripts look for have to agree. Set them once in the shell and use the
same values for both steps:

```sh
pip install -e ".[model]"

export PLMATD_MODEL=esmc-300m
export PLMATD_DEVICE=auto          # or cuda, cpu, mps

python analysis/esmc_jacobian_gate.py \
  --model "$PLMATD_MODEL" \
  --device "$PLMATD_DEVICE" \
  --save-jacobian

for c in 5.5 5.75 6.0 6.5 7.0; do
  PLMATD_STRUCT=sc$c python analysis/diag_alpha3_plmw_nulls.py
done
```

The defaults, if nothing is exported, are `esmc-300m` on `mps`, the environment the paper's
numbers were computed in; a cache built with `--device auto` lands under `_auto.npz` and is
not found unless `PLMATD_DEVICE=auto` is set as well. On CPU the Jacobian is $20L$ forward
passes and takes correspondingly longer.

In PowerShell:

```powershell
$env:PLMATD_MODEL  = "esmc-300m"
$env:PLMATD_DEVICE = "cuda"

python analysis/esmc_jacobian_gate.py `
  --model $env:PLMATD_MODEL `
  --device $env:PLMATD_DEVICE `
  --save-jacobian

foreach ($c in "5.5","5.75","6.0","6.5","7.0") {
  $env:PLMATD_STRUCT = "sc$c"
  python analysis/diag_alpha3_plmw_nulls.py
}
```

`diag_electrostatic_connectivity.py` needs no cache but does need OpenMM and PDBFixer,
which are the `energy` extra: `pip install -e ".[energy]"`. It rebuilds the force field
itself, and hydrogen placement is not deterministic, so its own numbers move slightly
between preparations; the ranges quoted in the paper are taken over the threshold grid, not
over preparations. `diag_forcefield_edge_stats.py` avoids that by reading the frozen matrix.

## Inputs

| Input | Where it comes from | Tracked here |
|---|---|---|
| `data/pdb/1be9.pdb` | RCSB; see `data/README.md` | no |
| `data/pdz3/hidalgo2026/Suppl_table_energies.xlsx` | the deposition recorded in `data/README.md`; reading it needs `openpyxl`, now a declared dependency | no |
| `data/pdz3/energy/energy_W_frozen.npz` | shipped, because hydrogen placement is not deterministic | yes |
| `cache/J/...npz` | built by the command above | no |

## License

MIT. See [LICENSE](LICENSE).
