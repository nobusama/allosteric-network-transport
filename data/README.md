# `data/` — where the inputs go, and where to get them

This directory includes the authors’ own force-field calculations. Every other
input the paper scores against is a third-party deposition published under its
own terms, those terms have not been checked one by one, and so none of them is
redistributed here: they must be obtained separately from the sources below.

`quickstart.py` needs none of this. It builds the network from a sequence you
supply. Only the scripts under `analysis/`, which reproduce the paper, read from
here.

Positions are given in the numbering each script uses. Note that two numbering
conventions appear in the PDZ3 literature and they differ by four: the ATD paper
and the deep mutational scans use an offset of 296 (His76 is His372), while the
infrared and molecular dynamics studies use 300. Mixing them moves every residue
by four.

## Structures

From the RCSB PDB (`https://files.rcsb.org/download/<id>.pdb`), into `data/pdb/`:

| file | entry | used for |
|---|---|---|
| `1be9.pdb` | 1BE9 | PSD95 PDZ3 with the CRIPT peptide; the contact and force-field networks, and every structural covariate |
| `2vwf.pdb` | 2VWF | GRB2 C-terminal SH3 with its peptide |

## Per-residue measurements

**PSD95 PDZ3, deep mutational scan.** Hidalgo-Carcedo et al., *Nat. Commun.*
**17**, 2934 (2026), doi:10.1038/s41467-026-69673-w. Deposited at Zenodo,
doi:10.5281/zenodo.16411462 (`Data_pdzext.zip`, 269 MB), with reads at GEO
GSE299757 and code at `github.com/lehner-lab/pdzext`. Into
`data/pdz3/hidalgo2026/`: the supplementary energies table and the per-site
enrichment files. Mutations cover positions 312-377 only, which is why the
distal helix (394-402) can serve as a source and not as a scored residue.

**GRB2-SH3, binding and folding free energies.** Faure et al., *Nature* **604**,
175-183 (2022), doi:10.1038/s41586-022-04586-4; reads at GEO GSE184042. The
processed weights are in the `Data.zip` that `github.com/lehner-lab/doubledeepms`
points to. Into `data/sh3/`. Used only for the contact-threshold selection
experiment, which is why SH3 is not a test system anywhere in the paper.

## Coupling free energies from double-mutant cycles

**Ligand side chains as the source.** Laursen, Kliche, Gianni & Jemth, *PNAS*
**117**, 24294-24304 (2020), doi:10.1073/pnas.2007201117 (PMC7533695). Dataset
S1E carries the coupling free energies. Into `data/pdz3/laursen2020/`.

**His372 as the source.** Chi et al., *PNAS* **105**, 4679-4684 (2008),
doi:10.1073/pnas.0711732105 (PMC2290805). Table 1. Into `data/pdz3/chi2008/`.
Two cautions from that paper, which the analysis respects: the column labelled
`probability` is a posterior probability that the coupling exceeds zero and is
not a p-value, and the R-squared the authors report is for probability against
distance, over 5-20 angstroms and with one outlier removed.

## Comparison methods

**Ohm**, per-residue allosteric coupling from the structure. The outputs for
1BE9 and 2VWF are in the same Faure et al. deposition as the SH3 data, so the
web server does not have to be run. Into `data/pdz3/ohm/` and `data/sh3/`. In
both files the zeros mark the source set, which is the binding site.

**Coevolution** (`plmc`, the inference engine behind EVcouplings). Not a
download: the alignments are Pfam full alignments fetched from the InterPro API,

```
curl -sL -o PF00595.full "https://www.ebi.ac.uk/interpro/wwwapi/entry/pfam/PF00595/?annotation=alignment:full"
```

PDZ3 is PF00595.30 with focus `DLG4_RAT/313-391`. The alignment itself is
hundreds of megabytes expanded and is not kept; the coupling files `plmc` writes are small and go into
`data/b4a/`. How `plmc` was invoked, and how a per-residue scalar is taken from
its output, is fixed in the docstring of `plmatd/evcouplings.py`, which was
written before the comparison was run.

## Text sources

Gautier, Laursen, Jemth & Gianni, *Protein Eng. Des. Sel.* **31**, 367-373
(2018), doi:10.1093/protein/gzy033 (PMC6508479, CC BY) is the review whose point
about method dependence the paper answers; the body text was taken from the PMC
record into `data/pdz3/gautier2018/`.

## One input that is not third-party

The force-field network is our own output, and it cannot be rebuilt bit for bit:
adding hydrogens with PDBFixer or OpenMM's `Modeller` is not deterministic, so
the same structure and the same command give slightly different edge weights
each time. The weights agree between preparations to a rank correlation of
+0.975 to +0.987, but the arrival-order readout is a rank correlation over five
residues, where the one swap actually seen between preparations, A347 against
L353, moves it by 0.103, and the full spread over preparations, +0.67 to +0.87,
is two such swaps. The matrix the paper
reports was therefore frozen (84 kB, under `data/pdz3/energy/`), and the
variation over repeated preparations is reported as a range rather than a point.
It is the one input shipped with this release, under `data/pdz3/energy/`, with
its own README. If you rebuild it from 1BE9 yourself, expect a value inside that
range rather than the same number.
