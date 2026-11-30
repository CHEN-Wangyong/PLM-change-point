#!/usr/bin/env python3
"""
Error-distribution sensitivity experiment for the frozen v106 semiparametric simulation.

IMPORTANT
---------
Do NOT replace the original files used for the formal v106 simulations:

    src/semiparametric_runner.py
    src/dgp_semiparametric.py

This script works with those frozen files exactly as they are.

It temporarily replaces only the data-generator function INSIDE each worker
process, using dgp_error_sensitivity.py.  The frozen v106 run_conditions()
pipeline is otherwise unchanged.

Formal design
-------------
Scenario: S2
n = 200
p_n = 100
tau0 = 0.50
C_delta in {0, 2, 3, 4, 5, 6, 7, 8}
Monte Carlo replications = 500
Multiplier bootstrap B = 500
Cross-fitting folds R = 5

New error families to run:
    normal
    t3
    contaminated_normal

The original S2 experiment already provides the t5 baseline and should not be rerun.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from functools import partial
from pathlib import Path

# Prevent nested BLAS/OpenMP oversubscription.
for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

# Frozen original v106 runner.
import semiparametric_runner as frozen_runner

# New wrapper that reproduces the original v106 DGP exactly except for e_t.
from dgp_error_sensitivity import generate_semiparametric_dataset_error


SCENARIO = "S2"
N = 200
P = 100
TAU0 = 0.50

SIGNALS = (0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)

MC_DEFAULT = 500
B_DEFAULT = 500
R_DEFAULT = 5

ERROR_FAMILIES = (
    "normal",
    "t3",
    "contaminated_normal",
    "t5",  # validation only; formal t5 already exists in the main S2 results
)

SEED_BASE = 7_200_000


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for C, allg in df.groupby("C_delta", sort=True):
        g = allg[allg["failed"] == 0].copy()

        attempts = int(allg["rep_index"].nunique())
        reps = int(g["rep_index"].nunique()) if len(g) else 0
        failures = int((allg["failed"] == 1).sum())

        if len(g):
            q = float(g["reject"].mean())
            mcse = float(np.sqrt(q * (1.0 - q) / len(g)))
        else:
            q = np.nan
            mcse = np.nan

        row = {
            "scenario": SCENARIO,
            "error_family": (
                str(g["error_design"].iloc[0])
                if len(g) and "error_design" in g.columns
                else ""
            ),
            "n": N,
            "p": P,
            "tau0": TAU0,
            "C_delta": float(C),
            "delta": float(g["delta"].iloc[0]) if len(g) else np.nan,
            "metric": "size" if float(C) == 0.0 else "power",
            "attempts": attempts,
            "reps": reps,
            "failures": failures,
            "rejection": q,
            "mcse": mcse,
            "median_runtime_sec": (
                float(g["runtime"].median()) if len(g) else np.nan
            ),
            "eta_boundary_rate": (
                float(g["eta_boundary"].mean())
                if len(g) and "eta_boundary" in g.columns
                else np.nan
            ),
            "omega_mse": (
                float(g["omega_mse"].mean())
                if len(g) and "omega_mse" in g.columns
                else np.nan
            ),
            "muX_mse": (
                float(g["muX_mse"].mean())
                if len(g) and "muX_mse" in g.columns
                else np.nan
            ),
            "muY_mse": (
                float(g["muY_mse"].mean())
                if len(g) and "muY_mse" in g.columns
                else np.nan
            ),
        }

        if float(C) > 0.0 and len(g):
            loc = g["locerr"].astype(float)
            row.update({
                "median_locerr": float(loc.median()),
                "q90_locerr": float(loc.quantile(0.90)),
                "median_abs_tau_error": float((loc / N).median()),
                "q90_abs_tau_error": float((loc / N).quantile(0.90)),
            })

            gr = g[g["reject"] == 1].copy()
            if len(gr):
                loc_r = gr["locerr"].astype(float)
                row.update({
                    "median_locerr_rejected": float(loc_r.median()),
                    "q90_locerr_rejected": float(loc_r.quantile(0.90)),
                    "median_abs_tau_error_rejected": float((loc_r / N).median()),
                    "q90_abs_tau_error_rejected": float(
                        (loc_r / N).quantile(0.90)
                    ),
                    "prob_abs_tau_error_le_005_rejected": float(
                        ((loc_r / N) <= 0.05).mean()
                    ),
                })
            else:
                row.update({
                    "median_locerr_rejected": np.nan,
                    "q90_locerr_rejected": np.nan,
                    "median_abs_tau_error_rejected": np.nan,
                    "q90_abs_tau_error_rejected": np.nan,
                    "prob_abs_tau_error_le_005_rejected": np.nan,
                })
        else:
            row.update({
                "median_locerr": np.nan,
                "q90_locerr": np.nan,
                "median_abs_tau_error": np.nan,
                "q90_abs_tau_error": np.nan,
                "median_locerr_rejected": np.nan,
                "q90_locerr_rejected": np.nan,
                "median_abs_tau_error_rejected": np.nan,
                "q90_abs_tau_error_rejected": np.nan,
                "prob_abs_tau_error_le_005_rejected": np.nan,
            })

        rows.append(row)

    return pd.DataFrame(rows).sort_values("C_delta").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run one error-family sensitivity experiment using the frozen v106 pipeline."
    )

    ap.add_argument("--error", choices=ERROR_FAMILIES, required=True)
    ap.add_argument("--jobs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--reps", type=int, default=MC_DEFAULT)
    ap.add_argument("--B", type=int, default=B_DEFAULT)
    ap.add_argument("--R", type=int, default=R_DEFAULT)

    ap.add_argument(
        "--max-new",
        type=int,
        default=None,
        help="Run at most this many previously unfinished replication indices.",
    )

    ap.add_argument(
        "--outdir",
        default=str(ROOT / "results" / "error_grid"),
    )

    args = ap.parse_args()

    family = str(args.error)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    raw_path = outdir / f"{family}_raw.csv"
    summary_path = outdir / f"{family}_summary.csv"

    old = pd.read_csv(raw_path) if raw_path.exists() else pd.DataFrame()

    # Remove obsolete exploratory C_delta=1 rows if present.
    if len(old) and "C_delta" in old.columns:
        old = old[old["C_delta"] != 1.0].copy()

    needed_C = set(SIGNALS)

    def complete(rep: int) -> bool:
        if len(old) == 0:
            return False
        if "rep_index" not in old.columns:
            return False

        h = old[old["rep_index"] == rep]

        if "error_design" in h.columns:
            h = h[h["error_design"].astype(str) == family]

        observed = set(map(float, h["C_delta"].tolist()))
        return needed_C.issubset(observed)

    target = int(args.reps)
    todo_all = [rep for rep in range(target) if not complete(rep)]
    todo = todo_all[: int(args.max_new)] if args.max_new is not None else todo_all

    conditions = [(C, "main") for C in SIGNALS]

    def one(rep: int):
        # This assignment is performed INSIDE each loky worker.
        # frozen_runner.run_conditions() then uses the same frozen pipeline,
        # but its global generator points to our error-family wrapper.
        frozen_runner.generate_semiparametric_dataset = partial(
            generate_semiparametric_dataset_error,
            error_family=family,
        )

        rows = frozen_runner.run_conditions(
            seed=SEED_BASE + rep,
            scenario=SCENARIO,
            conditions=conditions,
            n=N,
            p=P,
            tau0=TAU0,
            R=args.R,
            Bboot=args.B,
            inner_jobs=1,
            mean_jobs=1,
        )

        for row in rows:
            row["rep_index"] = int(rep)
            row["error_design"] = family

            if row.get("failed", 1) == 0:
                row["tau_hat"] = float(row["khat"]) / float(N)

                if float(row["C_delta"]) > 0.0:
                    row["abs_tau_error"] = (
                        abs(float(row["khat"]) - float(row["k0"])) / float(N)
                    )
                else:
                    # No true changepoint under H0.
                    row["abs_tau_error"] = np.nan
            else:
                row["tau_hat"] = np.nan
                row["abs_tau_error"] = np.nan

        return rows

    already = target - len(todo_all)

    print(
        "v106 error sensitivity (frozen original pipeline)\n"
        f"  error family = {family}\n"
        f"  S2, n={N}, p={P}, tau0={TAU0}\n"
        f"  C_delta = {SIGNALS}\n"
        f"  target reps = {target}, B={args.B}, R={args.R}\n"
        f"  jobs={args.jobs}, batch_size={args.batch_size}\n"
        f"  already complete = {already}/{target}\n"
        f"  this invocation will run = {len(todo)} replications",
        flush=True,
    )

    if not todo:
        print("Nothing to run. Requested cell is already complete.", flush=True)
        if len(old):
            summarize(old).to_csv(summary_path, index=False)
        return

    for a in range(0, len(todo), int(args.batch_size)):
        batch = todo[a : a + int(args.batch_size)]
        t0 = time.time()

        vals = Parallel(
            n_jobs=int(args.jobs),
            batch_size=1,
            backend="loky",
        )(
            delayed(one)(rep) for rep in batch
        )

        new = pd.DataFrame([row for rows in vals for row in rows])

        old = pd.concat([old, new], ignore_index=True) if len(old) else new

        key = ["error_design", "rep_index", "C_delta", "structure"]
        old = (
            old.sort_values(["rep_index", "C_delta"])
            .drop_duplicates(key, keep="last")
        )

        old = old[old["C_delta"] != 1.0].copy()

        old.to_csv(raw_path, index=False)
        summarize(old).to_csv(summary_path, index=False)

        completed = sum(complete(rep) for rep in range(target))

        print(
            f"[{family}] reps {batch[0]}..{batch[-1]} saved; "
            f"completed={completed}/{target}; "
            f"wall={time.time() - t0:.1f}s",
            flush=True,
        )

    print(
        f"\nCompleted output:\n  {raw_path}\n  {summary_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
