#!/usr/bin/env python3
"""Run the transport calculation on a protein of your own, from its sequence alone.

No structure, no alignment and no molecular dynamics trajectory are used. The
residue network is read from a protein language model (ESM Cambrian) by measuring
how its predictions respond to amino-acid substitutions, and the calculation is
solved on that network as a weighted graph.

    python quickstart.py --fasta my_protein.fasta --source 42
    python quickstart.py --sequence MKVLYAGHRTPIDEQNSWF --source 4 --targets 10,17

What you get, written to `out/`:

  * arrival order    -- when a perturbation at the source reaches each residue,
                        from the transient solution exp(-tL)
  * stationary field -- the potential phi and the node current I_m, which say
                        where the stationary flow goes
  * routes           -- if you give targets, the flow from source to target
                        decomposed into routes, with the share each one carries

Cost. The network is built from 20L forward passes of the model, which for a
115-residue domain is a few minutes on a laptop CPU; no GPU is required. The
result is cached under `cache/W`, so a second run on the same sequence is
instant.

Numbering. `--source` and `--targets` are 1-based positions in the sequence you
supply, not PDB residue numbers. Use `--offset` to print the output in the
numbering of a structure: with `--offset 296`, position 76 is reported as 372.

Caveats worth reading before you interpret anything.

  * The scores the model gives are substitution responses. They are not
    interaction energies, and the quantities computed from them are properties of
    the weighted graph, not measurements of molecular energy flux.
  * Where you put the source matters. A perturbation a cell delivers -- a ligand
    binding across an interface -- is a set of residues, not one. Pass several
    positions to `--source` to represent it.
  * In the domain studied in the accompanying paper the arrival order depended
    more on which residues are connected than on the weights on those edges, and
    the stationary flow spread over a region rather than running down one route.
    Expect a conducting region, not a pathway.

Companion code for "Allosteric pathways revisited: conduction without a dominant
path" (arXiv:2612.25498).
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from plmatd import config as cfg_mod, esmc, graph as g, io as pio, jacobian as jac  # noqa: E402

#: Edges per residue kept in the network. The networks compared in the paper were
#: all matched to the edge count of the structural contact graph of PSD95-PDZ3,
#: which at the 6.0 A side-chain threshold is 267 edges over 115 residues. That
#: ratio is carried over here as a default so the output is comparable with the
#: paper; it is a choice inherited from one domain, not a property of proteins.
DEFAULT_DENSITY = 267 / 115

#: Fraction of the injected heat that defines "has arrived". The same value is
#: used in the paper; S1 reports the sensitivity to it.
ARRIVAL_THRESHOLD = 0.003


def read_sequence(args: argparse.Namespace) -> str:
    """Return the one-letter sequence, from --sequence or a FASTA file."""
    if args.sequence:
        seq = "".join(args.sequence.split()).upper()
    else:
        lines = Path(args.fasta).read_text(encoding="utf-8").splitlines()
        records = [l for l in lines if l.startswith(">")]
        if len(records) > 1:
            # Concatenating them would build one chimeric sequence and every
            # number below would be computed on a protein that does not exist.
            raise SystemExit(
                f"{args.fasta} holds {len(records)} sequences. This reads one "
                "protein at a time: split the file, or pass the one you want "
                "with --sequence. Several chains concatenated into one input "
                "are also out of distribution for the model."
            )
        seq = "".join(l.strip() for l in lines if l and not l.startswith(">")).upper()
    unknown = set(seq) - set(esmc.AA20)
    if unknown:
        raise SystemExit(
            f"sequence contains characters the model has no column for: {sorted(unknown)}. "
            "Remove or substitute them before running."
        )
    if not seq:
        raise SystemExit("empty sequence")
    return seq


def match_density(W: np.ndarray, n_edges: int) -> np.ndarray:
    """Keep the `n_edges` strongest edges and drop the rest.

    A denser graph trivially carries more routes, so the number of edges has to
    be fixed before any statement about concentration of flow means anything.
    """
    W = np.asarray(W, dtype=float).copy()
    iu = np.triu_indices(W.shape[0], k=1)
    vals = W[iu]
    k = min(n_edges, int((vals > 0).sum()))
    if k <= 0:
        return np.zeros_like(W)
    thr = np.partition(vals, -k)[-k]
    out = np.where(W >= thr, W, 0.0)
    np.fill_diagonal(out, 0.0)
    return np.maximum(out, out.T)


def build_W(seq: str, cfg, model: str, device: str, cache_root: Path) -> np.ndarray:
    """Return the residue network for `seq`, computing it only if it is not cached."""
    cache = pio.WCache(cache_root)
    hit = cache.get(seq, source="jacobian", config_hash=cfg.hash(), model=model)
    if hit is not None:
        print(f"[cache] reusing the network for this sequence ({cache_root})")
        return hit[0]

    print(f"[model] loading {model} ...", flush=True)
    backend = esmc.ESMCBackend(model=model, device=device)
    print(f"[model] device={backend.device} dtype={backend.dtype}", flush=True)
    print(
        f"[jacobian] {20 * len(seq)} forward passes for {len(seq)} residues; "
        "this is the slow step",
        flush=True,
    )
    J = esmc.categorical_jacobian(backend, seq, progress=lambda m: print("   ", m, flush=True))
    W = jac.jacobian_to_W(J, cfg)
    cache.put(W, pio.WMeta(sequence=seq, source="jacobian", config_hash=cfg.hash(), model=model))
    return W


def arrival_times(W: np.ndarray, source: np.ndarray, n_steps: int = 400) -> np.ndarray:
    """First dimensionless time at which each residue holds ARRIVAL_THRESHOLD of the heat.

    Time is reported as lambda_2 * t, where lambda_2 is the smallest non-zero
    eigenvalue of the Laplacian, so that graphs of different overall scale are
    comparable. Residues that never cross the threshold come back as NaN; that
    happens when they sit in a component the source cannot reach.
    """
    L = g.laplacian(W)
    hk = g.HeatKernel.from_laplacian(L)
    lam2 = hk.lambda2
    T0 = np.zeros(W.shape[0])
    T0[source] = 1.0 / len(source)
    out = np.full(W.shape[0], np.nan)
    for tau in np.geomspace(1e-3, 50.0, n_steps):
        T = hk.evolve(tau / lam2, T0)
        hit = (T >= ARRIVAL_THRESHOLD) & np.isnan(out)
        out[hit] = tau
        if not np.isnan(out).any():
            break
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Transport on a residue network built from a sequence alone.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--fasta", help="FASTA file holding one sequence")
    src.add_argument("--sequence", help="the sequence itself, one-letter code")
    ap.add_argument(
        "--source", required=True,
        help="where the perturbation is applied: 1-based position, or several "
             "separated by commas (a binding interface is several residues)",
    )
    ap.add_argument(
        "--targets", default="",
        help="optional 1-based positions to decompose the flow into routes towards",
    )
    ap.add_argument("--offset", type=int, default=0,
                    help="add this to every position when printing, to match a structure")
    ap.add_argument("--density", type=float, default=DEFAULT_DENSITY,
                    help=f"edges kept per residue (default {DEFAULT_DENSITY:.2f}, from the paper)")
    ap.add_argument("--model", default="esmc-300m", help="esmc-300m or esmc-600m")
    ap.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    ap.add_argument("--out", default="out", help="directory for the output files")
    ap.add_argument("--cache", default="cache/W", help="directory for cached networks")
    ap.add_argument("--top", type=int, default=15, help="how many residues to print")
    args = ap.parse_args()

    seq = read_sequence(args)
    n = len(seq)

    def positions(text: str) -> np.ndarray:
        if not text.strip():
            return np.array([], dtype=int)
        try:
            vals = [int(v) for v in text.replace(" ", "").split(",") if v]
        except ValueError:
            raise SystemExit(f"could not read positions from {text!r}")
        bad = [v for v in vals if not 1 <= v <= n]
        if bad:
            raise SystemExit(f"positions outside the sequence (length {n}): {bad}")
        twice = sorted({v for v in vals if vals.count(v) > 1})
        if twice:
            # A repeated position would inject less current than it reports,
            # because the injection is divided by the number of entries.
            raise SystemExit(f"these positions are given more than once: {twice}")
        return np.array(vals, dtype=int) - 1

    source = positions(args.source)
    targets = positions(args.targets)
    if source.size == 0:
        raise SystemExit("--source is empty: there is nowhere to inject the current")
    both = sorted(set(source.tolist()) & set(targets.tolist()))
    if both:
        # The injection would add and subtract current at the same residue, and
        # the two cancel. Caught here, before the model is loaded, rather than
        # after the first output file has been written.
        raise SystemExit(
            "these positions are both a source and a target: "
            f"{[v + 1 for v in both]}"
        )
    if not np.isfinite(args.density * n) or args.density <= 0:
        raise SystemExit(f"--density must give a finite positive edge count, got {args.density}")
    label = lambda i: f"{seq[i]}{i + 1 + args.offset}"  # noqa: E731

    cfg, rec = cfg_mod.load_frozen(ROOT / "config" / "frozen.json")
    print(f"[config] frozen configuration {rec.config_hash[:8]}")
    if args.model != cfg.model:
        print(f"[config] warning: --model {args.model} differs from the frozen {cfg.model}. "
              "The paper's numbers were produced with the frozen one.")
        cfg = dataclasses.replace(cfg, model=args.model)

    W = build_W(seq, cfg, args.model, args.device, Path(args.cache))
    n_edges = int(round(args.density * n))
    W = match_density(W, n_edges)
    kept = int((np.triu(W, 1) > 0).sum())
    print(f"[graph] {n} residues, {kept} edges ({kept / n:.2f} per residue)")
    if kept == 0:
        raise SystemExit(
            f"--density {args.density} leaves no edges in a network of {n} residues; "
            "nothing can be transported on an empty graph"
        )
    if kept > n_edges:
        print(f"[graph] note: {n_edges} edges were asked for; edges of equal weight are "
              "kept together, so the count can come out above it")

    comps = g.n_components(g.laplacian(W))
    if comps > 1:
        print(f"[graph] warning: the network has {comps} components. Residues outside "
              "the component holding the source are unreachable: their arrival time is "
              "NaN, and their potential and current come back near zero because the "
              "pseudoinverse answers a projected problem, not because the current "
              "reaches them.")

    # --- transient: where the perturbation goes, and in what order ------------
    tau = arrival_times(W, source)
    order = np.argsort(np.where(np.isnan(tau), np.inf, tau))
    order = [i for i in order if i not in set(source.tolist())]

    # --- stationary: the potential and the current ---------------------------
    Lpinv = g.pinv_laplacian(g.laplacian(W))
    phi = g.potential(Lpinv, source)           # uniform reference, as in the paper
    F = g.edge_currents(W, phi)
    Im = g.node_currents(F, source=source)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Clear what this run is about to write, and what it will not write. Without
    # this, a run with no --targets leaves the previous run's routes.tsv in
    # place, where it reads as the result of this one.
    for stale in ("transport.tsv", "routes.tsv"):
        (out_dir / stale).unlink(missing_ok=True)
    table = out_dir / "transport.tsv"
    with table.open("w", encoding="utf-8") as fh:
        fh.write("position\tresidue\tarrival_tau\tphi\tnode_current\n")
        for i in range(n):
            fh.write(f"{i + 1 + args.offset}\t{seq[i]}\t"
                     f"{tau[i]:.6g}\t{phi[i]:.6g}\t{Im[i]:.6g}\n")

    src_txt = ", ".join(label(i) for i in source)
    print(f"\nSource: {src_txt}")
    print(f"\nFirst {args.top} residues reached (dimensionless time lambda_2 t):")
    for i in order[: args.top]:
        t = "never" if np.isnan(tau[i]) else f"{tau[i]:.3f}"
        print(f"   {label(i):>8}  {t}")

    rank = np.argsort(-Im)
    rank = [i for i in rank if i not in set(source.tolist())]
    print(f"\nTop {args.top} residues by node current I_m (where the stationary flow passes):")
    for i in rank[: args.top]:
        print(f"   {label(i):>8}  I_m = {Im[i]:.4g}   phi = {phi[i]:.4g}")

    # --- routes, if asked for ------------------------------------------------
    if targets.size:
        # Current cannot cross between components, so a target the source cannot
        # reach has infinite resistance and no route. The pseudoinverse does not
        # say so on its own: it answers a projected, balanced problem instead
        # and returns a finite, positive transmission.
        label_c = g.component_labels(W)
        stranded = [i for i in targets.tolist()
                    if label_c[i] not in {label_c[j] for j in source.tolist()}]
        if stranded:
            print("\n[flow] warning: no path from the source to "
                  + ", ".join(label(i) for i in stranded)
                  + ". Transmission to those residues is zero and no route exists;"
                  " they are dropped from the decomposition.")
            targets = np.array([i for i in targets.tolist() if i not in stranded],
                               dtype=int)
    if targets.size:
        R = g.effective_resistance(Lpinv, source, targets, W=W)
        if not np.isfinite(R):
            # The uniform-reference table is independent of the target set.
            # A projected field would solve a different injection problem.
            print(f"wrote {table} (uniform reference)")
            raise SystemExit(
                "The requested injection does not balance within each connected "
                "component. Transmission is zero. No routes.tsv was written. "
                "Choose sources and targets in the same component or change --density."
            )
        phi_t = g.potential(Lpinv, source, sink=targets, W=W)
        F_t = g.edge_currents(W, phi_t)
        paths = g.decompose_flow(F_t, phi_t, source, targets)
        # Each share is relative to the unit injection, including any
        # residual current omitted by the extraction limits.
        total = 1.0
        tgt_txt = ", ".join(label(i) for i in targets)
        print(f"\nFlow from {src_txt} to {tgt_txt}: transmission 1/R = {1.0 / R:.4g}")
        print(f"{len(paths)} routes were extracted; the widest carry:")
        cum = 0.0
        routes = out_dir / "routes.tsv"
        with routes.open("w", encoding="utf-8") as fh:
            fh.write("rank\tshare\tcumulative\troute\n")
            for k, p in enumerate(paths, 1):
                share = p.flow / total
                cum += share
                chain = " -> ".join(label(i) for i in p.nodes)
                fh.write(f"{k}\t{share:.6g}\t{cum:.6g}\t{chain}\n")
                if k <= 5:
                    print(f"   {k}. {share * 100:5.1f}%  {chain}")
        half = next((k for k, _ in enumerate(paths, 1)
                     if sum(p.flow for p in paths[:k]) / total >= 0.5), None)
        if half is None:
            print("   no set of extracted routes reaches half of the flow")
        else:
            print(f"   half of the flow needs {half} route(s)")
        print(f"   the {len(paths)} routes account for {cum * 100:.1f}% of the current "
              "injected at the source")
        if cum < 0.95:
            print("   extraction stopped before all current was assigned. "
                  "Check min_fraction and max_paths.")
        print(f"\nwrote {routes}")

    print(f"wrote {table}")
    print("\nThe quantities above are properties of this weighted graph. They say where a "
          "perturbation would spread on it, not what it does to the protein's function.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
