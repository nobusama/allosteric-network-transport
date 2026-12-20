"""The frozen configuration, and the record that says it was frozen.

The settings every analysis in the paper was run with are in
`config/frozen.json`, written before the main results were read. What freezing
buys is not optimality: it is that no value was chosen after seeing how it
scored. `load_frozen` is the only way the analyses obtain a configuration.

Two things are worth knowing about that file. `SEARCH_SPACE` below was written
down before any search and was then never run, so the defaults written on the
first day were used throughout; no selection entered the configuration, but
neither can it be claimed to be optimal. And the contact threshold is
deliberately not part of it, because an independent experimental dataset did not
discriminate between candidate values; the paper reports the whole grid instead.

`freeze` refuses to overwrite an existing record, so moving a frozen value takes
an explicit act that leaves a trace.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

__all__ = ["Config", "SEARCH_SPACE", "freeze", "load_frozen", "FROZEN_PATH"]

FROZEN_PATH = Path("config/frozen.json")


@dataclass(frozen=True)
class Config:
    """Everything that decides how W is built from a model."""

    # --- from the Jacobian to W ---
    apc: bool = True  # remove the rank-1 background (average product correction)
    exponent: float = 1.0  # p, how sharply the weights are contrasted
    symmetrize: bool = True  # leaving it asymmetric would mean a directed graph
    backbone_exclude: int = 2  # drop pairs with |i - j| <= k
    backbone_weight: float = 0.0  # w_bb, a chain term that also keeps the graph connected

    # --- readout ---
    readout: str = "phi"  # "phi" | "resistance" | "heat"
    heat_time: float = 1.0  # dimensionless time lambda_2 t, for readout="heat"

    # --- model ---
    # Every analysis in the paper ran with esmc-300m; see config/frozen.json.
    model: str = "esmc-600m"

    # --- W^mask, a secondary construction ---
    mask_layer: int = -1
    mask_metric: str = "cosine"  # "cosine" | "l2"

    def hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


#: The search space, fixed before any search. It was never run; see the module
#: docstring.
SEARCH_SPACE: dict[str, list] = {
    "apc": [True, False],
    "exponent": [1.0, 2.0],
    "backbone_exclude": [0, 2],
    "backbone_weight": [0.0, 0.1],
    "readout": ["phi", "resistance"],
}


@dataclass
class FrozenRecord:
    config: dict
    config_hash: str
    frozen_on: str
    tuned_on: str  # which system the settings were tuned on, if any
    search_space: dict
    git_commit: str = ""
    note: str = ""


def freeze(
    config: Config,
    frozen_on: str,
    tuned_on: str = "GRB2-SH3 (Faure 2022)",
    git_commit: str = "",
    note: str = "",
    path: str | Path = FROZEN_PATH,
) -> Path:
    """Declare the freeze, recording the configuration and its hash.

    Raises if a record already exists rather than overwriting it. Moving a
    frozen value means putting the old file aside by hand first, so that when
    and why it moved is on the record.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(
            f"{path} is already frozen. To change it, move the existing "
            "record aside so that the change leaves a trace."
        )
    rec = FrozenRecord(
        config=asdict(config),
        config_hash=config.hash(),
        frozen_on=frozen_on,
        tuned_on=tuned_on,
        search_space=SEARCH_SPACE,
        git_commit=git_commit,
        note=note,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(rec), indent=2, ensure_ascii=False), "utf-8")
    return path


def load_frozen(path: str | Path = FROZEN_PATH) -> tuple[Config, FrozenRecord]:
    """Read the frozen configuration. The analyses use no other source."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist; call freeze() before running an analysis."
        )
    rec = FrozenRecord(**json.loads(path.read_text("utf-8")))
    cfg = Config(**rec.config)
    if cfg.hash() != rec.config_hash:
        raise ValueError("the hash in the frozen record does not match its configuration")
    return cfg, rec
