"""Readers for the published experimental datasets used for scoring.

None of these data are redistributed here. Each is retrieved from the original
deposit; see `data/README.md` for the sources and the retrieval scripts.

| Dataset | Role | Local path |
|---|---|---|
| GRB2-SH3 (Faure et al., 2022) | Used only for choosing the contact threshold, so it is not a test set | `data/sh3/` |
| PSD95-PDZ3 (Faure et al., 2022) | Folding and binding free energies | `data/pdz3/` |
| PDZ3, distal-helix source (Hidalgo-Carcedo et al., 2026) | Per-residue binding, the thickest ruler used here | `data/pdz3/` |
| Laursen et al., 2020 / Chi et al., 2008 | Double-mutant cycles, two perturbation sites | `data/pdz3/` |
"""
