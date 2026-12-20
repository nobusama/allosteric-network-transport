# `plmatd/` — the library

Three kinds of module: the ones that build a residue network, the one that
solves transport on it, and the ones that score the result against data.

| module | what it does |
|---|---|
| `graph.py` | the transport itself: `L`, `L+`, `phi`, `I_m`, `F_ij`, effective resistance, `exp(-tL)`, decomposition of the flow into routes. Needs only `W` |
| `jacobian.py` | from a categorical Jacobian to `W`: gauge fixing, contraction, APC, the exponent, the chain term |
| `esmc.py` | loading ESM Cambrian, the forward passes, and the categorical Jacobian by finite differences |
| `attention.py` | attention maps as a network. In the paper this row behaves largely as a positional null |
| `mask.py` | `W^mask`, a secondary construction from masked-token embeddings |
| `structure.py` | a PDB file to a contact network, by shortest side-chain heavy-atom distance. No Biopython needed |
| `energy.py` | a force-field network: Amber14 ff14SB interaction energies, per residue pair |
| `evcouplings.py` | coevolution scores from `plmc`, read as a per-residue scalar and as a network |
| `nulls.py` | the null models: shuffled weights, degree-preserving rewiring, edge-count-only, sequence-separation-only |
| `eval.py` | AUROC, AUPRC, Spearman, enrichment, regression with covariates held fixed, stratification by sequence separation |
| `io.py` | saving and loading a network, and the cache keyed by sequence hash |
| `config.py` | the frozen configuration and the record that it was frozen |
| `viz.py` | PyMOL scripts and figure data |
| `datasets/` | readers for the evaluation data (the data themselves are not redistributed) |

## Using it

```python
import numpy as np
from plmatd import graph as g, jacobian as jac
from plmatd.config import load_frozen

cfg, _ = load_frozen()            # the frozen settings
W   = jac.jacobian_to_W(J, cfg)   # J from esmc.categorical_jacobian()
L   = g.laplacian(W)
P   = g.pinv_laplacian(L)

# The reference the current is drawn to is part of the question, so each
# readout is computed from the field its own boundary condition gives.
phi = g.potential(P, source=binding_site, sink=None)    # uniform reference
F   = g.edge_currents(W, phi)                           # Ohm's law
I   = g.node_currents(F)                                # current through each residue

if not np.isfinite(g.effective_resistance(P, binding_site, target, W=W)):
    raise ValueError("Unbalanced injection across connected components")
phi_t  = g.potential(P, source=binding_site, sink=target, W=W)   # two terminals
F_t    = g.edge_currents(W, phi_t)
routes = g.decompose_flow(F_t, phi_t, binding_site, target)
```

Passing the uniform-reference `phi` and `F` to `decompose_flow` is a mistake
that returns routes and shares silently: the current they carry is the one
flowing towards every residue at once, not the one flowing to the target. On
four residues in series with unit edges the route comes back carrying a
quarter of the injection instead of all of it.

`phi` and `I_m` answer different questions and are reported separately:
proximity to the source is not the same as lying on the way through.

Comparisons with experiment go through `eval.controlled_regression`, which asks
whether a score explains anything once the obvious structural explanations are
held fixed:

```python
from plmatd import eval as ev
ev.controlled_regression(I, ddG_bind, {
    "distance": d, "conservation": entropy, "ddG_fold": ddG_fold,
    "degree": deg, "rsasa": rsasa,
})
```

Those five are the covariates of one of the comparisons, not of all of them:
the paper runs a four-covariate regression for the distal-helix source and a
six-covariate one for the conduit score, and the two double-mutant-cycle
comparisons rest on ten and twelve residues and are reported as partial rank
correlations with no test. The shared point is the control itself. Without the
covariates the raw correlations look much stronger than they are.

## Tests

```
python -m pytest tests/ -q
```

`tests/test_graph.py` needs no model. It checks the implementation against
systems whose answers are known in closed form: series and parallel resistances,
Kirchhoff's law, the single-step score as the short-time limit, conservation of
the total, and the decomposition of a flow over two parallel routes.
