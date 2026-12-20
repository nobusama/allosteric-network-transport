"""Saving, loading and caching a network.

Building W is the only expensive step: the Jacobian costs 20L forward passes of
the model, while everything computed from it afterwards is instant. W is
therefore treated as a self-contained artefact that can be saved and read back,
rather than as a by-product of whichever script happened to build it, and it
always travels with the metadata needed to reproduce it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

__all__ = ["WMeta", "sequence_hash", "save_W", "load_W", "WCache"]


@dataclass
class WMeta:
    """The metadata a network must carry; without it W is not reproducible."""

    source: str  # "jacobian" | "attention" | "mask" | "structure" | "md"
    sequence: str = ""
    model: str = ""  # e.g. "esmc-300m"
    params: dict = field(default_factory=dict)  # APC, p, w_bb, layer, threshold, ...
    config_hash: str = ""  # hash of the frozen configuration
    created: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    notes: str = ""

    @property
    def seq_hash(self) -> str:
        return sequence_hash(self.sequence) if self.sequence else ""


def sequence_hash(sequence: str) -> str:
    """Hash of the sequence, used as the cache key."""
    norm = "".join(sequence.split()).upper()
    return hashlib.sha256(norm.encode("ascii")).hexdigest()[:16]


def save_W(path: str | Path, W: np.ndarray, meta: WMeta) -> Path:
    """Write W and its metadata to an npz file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix != ".npz":
        path = path.with_suffix(".npz")
    W = np.asarray(W, dtype=np.float32)
    np.savez_compressed(path, W=W, meta=json.dumps(asdict(meta), ensure_ascii=False))
    return path


def load_W(path: str | Path) -> tuple[np.ndarray, WMeta]:
    """Read a file written by save_W."""
    with np.load(Path(path), allow_pickle=False) as z:
        W = z["W"].astype(float)
        meta = WMeta(**json.loads(str(z["meta"])))
    return W, meta


class WCache:
    """A cache of networks, keyed by the hash of the sequence.

    The same sequence under the same settings is never built twice.
    """

    def __init__(self, root: str | Path = "cache/W"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def key(
        self,
        sequence: str,
        source: str,
        config_hash: str = "",
        model: str = "",
        dtype: str = "",
    ) -> str:
        """The cache key.

        The model has to be part of it. Without it, a network built with the
        600M model silently overwrote the 300M one for the same sequence and the
        same configuration. Putting the model in `Config` would make
        `config_hash` separate them, but the key carries it as well so that a
        caller who forgets to set it does not corrupt the cache.
        """
        parts = [source, sequence_hash(sequence)]
        if model:
            parts.append(model.replace("/", "-"))
        if dtype:
            parts.append(dtype)
        parts.append(config_hash[:8])
        return "_".join(parts)

    def path(
        self,
        sequence: str,
        source: str,
        config_hash: str = "",
        model: str = "",
        dtype: str = "",
    ) -> Path:
        return self.root / f"{self.key(sequence, source, config_hash, model, dtype)}.npz"

    def get(
        self,
        sequence: str,
        source: str,
        config_hash: str = "",
        model: str = "",
        dtype: str = "",
    ) -> tuple[np.ndarray, WMeta] | None:
        p = self.path(sequence, source, config_hash, model, dtype)
        return load_W(p) if p.exists() else None

    def put(self, W: np.ndarray, meta: WMeta) -> Path:
        return save_W(
            self.path(
                meta.sequence,
                meta.source,
                meta.config_hash,
                meta.model,
                str(meta.params.get("dtype", "")),
            ),
            W,
            meta,
        )
