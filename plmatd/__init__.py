"""Transport on residue networks, including networks read from a protein language model.

Companion code for "Allosteric pathways revisited: conduction without a dominant
path" (arXiv:2612.25498). The package builds a weighted residue graph from one of
several sources -- force-field interaction energies, structural contacts, or
substitution responses from a protein language model -- and solves transient
diffusion and stationary flow on it.
"""

__version__ = "0.1.0.dev0"

from . import config, eval, graph, io, jacobian, nulls, structure  # noqa: F401
