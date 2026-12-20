"""Loading ESM Cambrian, running it, and building the categorical Jacobian.

The weights are open. `EvolutionaryScale/esmc-300m-2024-12` and
`esmc-600m-2024-12` are both ungated: no Hugging Face token and no Forge API key
are needed, and `ESMC.from_pretrained` from the `esm` package fetches them on
first use.

The Jacobian is built by **finite differences**, 20L forward passes, and not by
autograd. This is deliberate, not a shortcut: the categorical Jacobian is
defined as a difference over discrete substitutions, so an autograd gradient
would be a different object, a continuous relaxation of it. The published work
this construction comes from uses differences as well, and the contact-recovery
figures it is checked against were measured against that definition.

For a 115-residue domain that is 2,300 forward passes, a few minutes on a laptop
CPU or MPS. No GPU is required.

Before any of the analyses were run, the construction had to clear one gate:
reproducing the contact-recovery accuracy reported for the categorical Jacobian
in the literature, measured by `analysis/esmc_jacobian_gate.py`.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np

__all__ = ["ESMCBackend", "categorical_jacobian", "AA20", "MODEL_ALIASES"]

AA20 = "ACDEFGHIKLMNPQRSTVWY"

#: Our spelling (hyphen, as in config.py) to the `esm` package's (underscore).
# The chain-break token the tokenizer carries (`chain_break_token`, id 31). It is
# inherited from the ESM3 design, so using it is not a trick, but whether this
# model ever saw more than one chain in training is a separate question.
CHAINBREAK = "|"

MODEL_ALIASES = {
    "esmc-300m": "esmc_300m",
    "esmc-600m": "esmc_600m",
    "esmc_300m": "esmc_300m",
    "esmc_600m": "esmc_600m",
}


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class ESMCBackend:
    """A thin layer over the model.

    Only numpy crosses this boundary; torch does not reach the caller. Every
    array returned has length L, with BOS and EOS removed, and columns for the
    twenty standard amino acids only.
    """

    def __init__(
        self,
        model: str = "esmc-300m",
        device: str = "auto",
        use_flash_attn: bool = False,
        force_fp32: bool = True,
    ):
        import torch
        from esm.models.esmc import ESMC

        if model not in MODEL_ALIASES:
            raise ValueError(
                f"unknown model {model!r}; available: {sorted(MODEL_ALIASES)}"
            )
        self.model_name = model
        self.device = _resolve_device(device)
        # flash-attn is unavailable on Apple Silicon, so it is off by default.
        self._model = (
            ESMC.from_pretrained(
                MODEL_ALIASES[model], device=self.device, use_flash_attn=use_flash_attn
            )
            .eval()
            .requires_grad_(False)
        )
        # The loader casts to bfloat16 on anything but CPU. The Jacobian is a
        # difference of logits, and in bfloat16, with about three significant
        # digits, the weak long-range couplings round away. Cast back to float32.
        if force_fp32:
            self._model = self._model.float()
        self.dtype = str(next(self._model.parameters()).dtype).replace("torch.", "")
        self._torch = torch
        tk = self._model.tokenizer
        self.aa_ids = np.array(
            [tk.convert_tokens_to_ids(a) for a in AA20], dtype=np.int64
        )
        if np.any(self.aa_ids < 0):
            raise RuntimeError("could not resolve the token ids of the twenty amino acids")

    # ---------------------------------------------------------------- basics

    def _tokenize(self, sequences: list[str]):
        """Tokens, (B, L+2). Every sequence in the batch must be the same length."""
        lengths = {len(s) for s in sequences}
        if len(lengths) != 1:
            raise ValueError(
                "do not mix sequences of different length: padding affects the result"
            )
        return self._model._tokenize(sequences)

    def _forward(self, tokens, output_attentions: bool = False):
        with self._torch.inference_mode():
            return self._model(
                sequence_tokens=tokens, output_attentions=output_attentions
            )

    def logits(self, sequences: list[str], batch_size: int = 16) -> np.ndarray:
        """Logits, (B, L, 20): no mask, and only the twenty standard columns."""
        if isinstance(sequences, str):
            raise TypeError("logits() takes a list; for a single sequence pass [seq]")
        out = []
        for s in range(0, len(sequences), batch_size):
            chunk = sequences[s : s + batch_size]
            tokens = self._tokenize(chunk)
            lg = self._forward(tokens).sequence_logits  # (b, L+2, vocab)
            lg = lg[:, 1:-1, :][:, :, self.aa_ids]  # drop BOS/EOS, keep 20 columns
            out.append(lg.float().cpu().numpy())
        return np.concatenate(out, axis=0)

    def attention(
        self, sequence: str, average: bool = False, renormalize: bool = True
    ) -> np.ndarray:
        """Attention maps, as `(layer, head, L, L)`.

        With `average=True`, the mean over all layers and heads, `(L, L)`, which
        is what published single-hop methods use.

        With `renormalize=True`, the default, each query row is divided by the
        weight that remains after BOS and EOS are dropped. Skipping this is a
        mistake, and symmetrising does not repair it: a residue that attends
        strongly to BOS or EOS has all of its residue-to-residue weights scaled
        down together, and that per-residue scale survives symmetrisation and
        enters the APC correction as a spurious row effect. Set it to False only
        to match a published definition that does not renormalise.
        """
        tokens = self._tokenize([sequence])
        att = self._forward(tokens, output_attentions=True).attentions
        if att is None:
            raise RuntimeError("the forward pass returned no attentions")
        a = self._torch.stack([x[0] for x in att])  # (layer, head, L+2, L+2)
        a = a[:, :, 1:-1, 1:-1].float().cpu().numpy()
        if renormalize:
            row = a.sum(axis=-1, keepdims=True)
            a = np.divide(a, row, out=np.zeros_like(a), where=row > 0)
        return a.mean(axis=(0, 1)) if average else a

    def hidden(self, sequence: str, layer: int = -1) -> np.ndarray:
        """Hidden states of the final layer, `(L, d)`, for the masking network.

        Intermediate layers are unavailable: the forward pass of `esm` 3.5.0
        does not return them. Searching over layers would need forward hooks;
        since the masking network is a secondary construction, the final layer
        is enough here.
        """
        if layer != -1:
            raise NotImplementedError(
                "intermediate layers are unavailable: the forward pass of esm "
                "3.5.0 does not return hidden_states"
            )
        tokens = self._tokenize([sequence])
        h = self._forward(tokens).embeddings
        return h[0, 1:-1, :].float().cpu().numpy()

    @property
    def mask_token_id(self) -> int:
        tk = self._model.tokenizer
        mid = tk.convert_tokens_to_ids(tk.mask_token)
        if mid is None or mid < 0:
            raise RuntimeError("could not resolve the id of the mask token")
        return int(mid)

    def hidden_masked(
        self,
        sequence: str,
        positions: list[int] | None = None,
        batch_size: int = 16,
        progress: Callable[[str], None] | None = None,
    ) -> np.ndarray:
        """Hidden states with position i replaced by `<mask>`, for each i.

        Returns `(len(positions), L, d)`; `positions=None` means every position.
        Costs L forward passes, a twentieth of the Jacobian.
        """
        n = len(sequence)
        positions = list(range(n)) if positions is None else list(positions)
        base_tokens = self._tokenize([sequence])  # (1, L+2)
        mid = self.mask_token_id
        out = []
        t0 = time.time()
        for s in range(0, len(positions), batch_size):
            chunk = positions[s : s + batch_size]
            tok = base_tokens.repeat(len(chunk), 1).clone()
            for row, i in enumerate(chunk):
                tok[row, i + 1] = mid  # +1 for BOS
            h = self._forward(tok).embeddings  # (b, L+2, d)
            out.append(h[:, 1:-1, :].float().cpu().numpy())
            if progress is not None and (s // batch_size) % 5 == 0:
                done = min(s + batch_size, len(positions))
                progress(
                    f"  mask {done}/{len(positions)} forward "
                    f"({time.time() - t0:.0f}s)"
                )
        return np.concatenate(out, axis=0)


# ------------------------------------------------------------------ Jacobian


def categorical_jacobian(
    backend: ESMCBackend,
    sequence: str,
    batch_size: int = 16,
    dtype=np.float32,
    progress: Callable[[str], None] | None = None,
) -> np.ndarray:
    """J[i,a,j,b] = l_jb(x_{i->a}) - l_jb(x), by finite differences.

    Returns `(L, 20, L, 20)` at a cost of 20L forward passes.

    All twenty substitutions are made at every position, the wild-type amino
    acid included. The wild-type row is exactly zero, but the double centring in
    `jacobian.gauge_fix` acts on each (i,j) block independently, so a zero row
    does not reach any other block; it is kept to match the published
    definition. The same holds for the i = j blocks, which have no meaning:
    nothing leaks out of them, and `jacobian.contract` zeroes the diagonal at
    the end.
    """
    if not isinstance(sequence, str):
        raise TypeError("sequence must be a single string")
    seq = sequence.strip().upper()
    bad = set(seq) - set(AA20) - {CHAINBREAK}
    if bad:
        raise ValueError(f"the sequence contains letters outside the standard twenty: {sorted(bad)}")
    n = len(seq)
    # The chain break `|` is not substituted; its rows and columns of J stay
    # zero and the caller drops them. Note that concatenating several chains
    # into one input is out of distribution for this model.
    mutable = [i for i, c in enumerate(seq) if c != CHAINBREAK]

    J = np.zeros((n, 20, n, 20), dtype=dtype)

    # Lay the substituted sequences out in (i, a) order and run them in batches.
    variants = [
        (i, a_idx, seq[:i] + a + seq[i + 1 :])
        for i in mutable
        for a_idx, a in enumerate(AA20)
    ]
    t0 = time.time()
    for s in range(0, len(variants), batch_size):
        chunk = variants[s : s + batch_size]
        # Subtract the wild type from the same batch. Taking the baseline from
        # a separate forward pass with batch size 1 changes the kernels and the
        # order of accumulation, and that difference lands directly in the
        # finite difference - far enough, for the small long-range entries, to
        # flip their sign. Subtracting within the batch removes it.
        lg = backend.logits(
            [seq] + [c[2] for c in chunk], batch_size=len(chunk) + 1
        )
        base, muts = lg[0], lg[1:]
        for (i, a_idx, _), row in zip(chunk, muts):
            J[i, a_idx] = (row - base).astype(dtype)
        if progress is not None and (s // batch_size) % 10 == 0:
            done = min(s + batch_size, len(variants))
            el = time.time() - t0
            eta = el / max(done, 1) * (len(variants) - done)
            progress(
                f"  Jacobian {done}/{len(variants)} forward "
                f"({el:.0f}s elapsed, about {eta:.0f}s left)"
            )
    return J
