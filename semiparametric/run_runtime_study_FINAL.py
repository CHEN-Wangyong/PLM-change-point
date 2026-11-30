#!/usr/bin/env python3
"""
Serial runtime benchmark for the frozen v106 semiparametric procedure.

Purpose
-------
Measure the wall-clock time for ONE complete changepoint test on ONE simulated
data set. Unlike the formal power simulations, this script passes only one
condition to run_conditions(), so the reported time is not the joint time for
multiple C_delta values.

Frozen benchmark design
-----------------------
Scenario: S2
tau0:     0.50
C_delta:  5.0
R:        5
B:        500

Grid:
    n in {150, 200, 300, 400}
    p in {50, 100, 200}

Default repetitions per (n,p) cell:
    30

Important
---------
The benchmark is deliberately serial:
    outer jobs = 1
    inner_jobs = 1
    mean_jobs = 1

Do not run several copies of this script simultaneously if the resulting
numbers will be reported as formal computation times.

Examples
--------
Smoke test for one cell:
    python run_runtime_study_FINAL.py --n 150 --p 50 --max-new 3

Finish that cell:
    python run_runtime_study_FINAL.py --n 150 --p 50

Run all 12 cells sequentially:
    python run_runtime_study_FINAL.py --all

Outputs
-------
results/runtime_study/n150_p50_raw.csv
results/runtime_study/n150_p50_summary.csv
...
results/runtime_study/runtime_summary_all.csv
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# Prevent hidden BLAS/OpenMP parallelism so that the benchmark is serial.
for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_v] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from semiparametric_runner import run_conditions


# ---------------------------------------------------------------------------
# Frozen runtime-study design
# ---------------------------------------------------------------------------
SCENARIO = "S2"
TAU0 = 0.50
C_DELTA = 5.0
STRUCTURE = "main"

N_GRID = (150, 200, 300, 400)
P_GRID = (50, 100, 200)

REPS_DEFAULT = 30
R_DEFAULT = 5
B_DEFAULT = 500

SEED_BASE = 9_400_000


def summarize_cell(df: pd.DataFrame, n: int, p: int) -> pd.DataFrame:
    """Return a one-row runtime summary for one (n,p) cell."""
    ok = df[df["failed"] == 0].copy()

    reps = int(ok["rep_index"].nunique()) if len(ok) else 0
    failures = int((df["failed"] == 1).sum()) if len(df) else 0

    if reps:
        x = ok["runtime_sec"].astype(float)
        runner_x = ok["runner_runtime_sec"].astype(float)

        row = {
            "scenario": SCENARIO,
            "n": int(n),
            "p": int(p),
            "tau0": TAU0,
            "C_delta": C_DELTA,
            "R": int(ok["R"].iloc[0]),
            "B": int(ok["Bboot"].iloc[0]),
            "reps": reps,
            "failures": failures,
            "mean_runtime_sec": float(x.mean()),
            "sd_runtime_sec": float(x.std(ddof=1)) if reps > 1 else np.nan,
            "median_runtime_sec": float(x.median()),
            "q25_runtime_sec": float(x.quantile(0.25)),
            "q75_runtime_sec": float(x.quantile(0.75)),
            "min_runtime_sec": float(x.min()),
            "max_runtime_sec": float(x.max()),
            "mean_runner_runtime_sec": float(runner_x.mean()),
        }
    else:
        row = {
            "scenario": SCENARIO,
            "n": int(n),
            "p": int(p),
            "tau0": TAU0,
            "C_delta": C_DELTA,
            "R": np.nan,
            "B": np.nan,
            "reps": 0,
            "failures": failures,
            "mean_runtime_sec": np.nan,
            "sd_runtime_sec": np.nan,
            "median_runtime_sec": np.nan,
            "q25_runtime_sec": np.nan,
            "q75_runtime_sec": np.nan,
            "min_runtime_sec": np.nan,
            "max_runtime_sec": np.nan,
            "mean_runner_runtime_sec": np.nan,
        }

    return pd.DataFrame([row])


def refresh_all_summary(outdir: Path) -> None:
    """Collect all completed cell summaries into one CSV."""
    frames = []

    for path in sorted(outdir.glob("n*_p*_summary.csv")):
        try:
            d = pd.read_csv(path)
        except Exception:
            continue

        if {"n", "p", "mean_runtime_sec", "reps"}.issubset(d.columns):
            frames.append(d)

    if not frames:
        return

    out = pd.concat(frames, ignore_index=True)
    out = (
        out.sort_values(["n", "p"])
        .drop_duplicates(["n", "p"], keep="last")
        .reset_index(drop=True)
    )

    out.to_csv(
        outdir / "runtime_summary_all.csv",
        index=False,
    )


def run_cell(
    *,
    n: int,
    p: int,
    target_reps: int,
    R: int,
    B: int,
    max_new: int | None,
    outdir: Path,
) -> None:
    """Run or resume one serial runtime cell."""

    raw_path = outdir / f"n{n}_p{p}_raw.csv"
    summary_path = outdir / f"n{n}_p{p}_summary.csv"

    old = (
        pd.read_csv(raw_path)
        if raw_path.exists()
        else pd.DataFrame()
    )

    if len(old):
        needed_cols = {
            "rep_index",
            "n",
            "p",
            "C_delta",
        }

        if needed_cols.issubset(old.columns):
            old = old[
                (old["n"] == n)
                & (old["p"] == p)
                & np.isclose(
                    old["C_delta"].astype(float),
                    C_DELTA,
                )
            ].copy()

    completed = (
        set(
            old.loc[
                old["failed"] == 0,
                "rep_index",
            ].astype(int).tolist()
        )
        if len(old) and "failed" in old.columns
        else set()
    )

    todo = [
        r
        for r in range(target_reps)
        if r not in completed
    ]

    if max_new is not None:
        todo = todo[: int(max_new)]

    print(
        "\n"
        "v106 serial runtime study\n"
        f"  scenario = {SCENARIO}\n"
        f"  n = {n}, p = {p}, tau0 = {TAU0}, C_delta = {C_DELTA}\n"
        f"  R = {R}, B = {B}\n"
        f"  target reps = {target_reps}\n"
        f"  already complete = {len(completed)}/{target_reps}\n"
        f"  this invocation will run = {len(todo)}\n"
        "  parallelism = serial (outer=1, inner_jobs=1, mean_jobs=1)",
        flush=True,
    )

    if not todo:
        if len(old):
            summarize_cell(
                old,
                n,
                p,
            ).to_csv(
                summary_path,
                index=False,
            )
            refresh_all_summary(outdir)

        print(
            "Nothing to run for this cell.",
            flush=True,
        )
        return

    for rep in todo:
        seed = SEED_BASE + int(rep)

        tic = time.perf_counter()

        rows = run_conditions(
            seed=seed,
            scenario=SCENARIO,
            conditions=[
                (
                    C_DELTA,
                    STRUCTURE,
                )
            ],
            n=n,
            p=p,
            tau0=TAU0,
            R=R,
            Bboot=B,
            inner_jobs=1,
            mean_jobs=1,
        )

        elapsed = float(
            time.perf_counter() - tic
        )

        if len(rows) != 1:
            raise RuntimeError(
                "Expected exactly one condition row, "
                f"received {len(rows)}."
            )

        row = dict(rows[0])

        runner_runtime = float(
            row.get(
                "runtime",
                np.nan,
            )
        )

        row["rep_index"] = int(rep)
        row["runtime_sec"] = elapsed
        row["runner_runtime_sec"] = runner_runtime
        row[
            "benchmark_type"
        ] = "single_dataset_single_condition_serial"

        if "runtime" in row:
            del row["runtime"]

        new = pd.DataFrame([row])

        old = (
            pd.concat(
                [old, new],
                ignore_index=True,
            )
            if len(old)
            else new
        )

        old = (
            old.sort_values(
                "rep_index"
            )
            .drop_duplicates(
                ["rep_index"],
                keep="last",
            )
            .reset_index(
                drop=True
            )
        )

        old.to_csv(
            raw_path,
            index=False,
        )

        summarize_cell(
            old,
            n,
            p,
        ).to_csv(
            summary_path,
            index=False,
        )

        refresh_all_summary(
            outdir
        )

        status = (
            "OK"
            if int(
                row.get(
                    "failed",
                    1,
                )
            ) == 0
            else "FAILED"
        )

        print(
            f"[n={n}, p={p}] "
            f"rep {rep + 1}/{target_reps}: "
            f"{elapsed:.2f} sec ({status})",
            flush=True,
        )

    print(
        "Saved:\n"
        f"  {raw_path}\n"
        f"  {summary_path}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Serial runtime benchmark "
            "for the frozen v106 procedure."
        )
    )

    ap.add_argument(
        "--n",
        type=int,
        choices=N_GRID,
        default=None,
    )

    ap.add_argument(
        "--p",
        type=int,
        choices=P_GRID,
        default=None,
    )

    ap.add_argument(
        "--all",
        action="store_true",
        help=(
            "Run/resume all 12 "
            "(n,p) cells sequentially."
        ),
    )

    ap.add_argument(
        "--reps",
        type=int,
        default=REPS_DEFAULT,
    )

    ap.add_argument(
        "--R",
        type=int,
        default=R_DEFAULT,
    )

    ap.add_argument(
        "--B",
        type=int,
        default=B_DEFAULT,
    )

    ap.add_argument(
        "--max-new",
        type=int,
        default=None,
        help=(
            "Run at most this many new "
            "replications PER requested cell. "
            "Useful for a smoke test, "
            "e.g. --max-new 3."
        ),
    )

    ap.add_argument(
        "--outdir",
        type=Path,
        default=(
            ROOT
            / "results"
            / "runtime_study"
        ),
    )

    args = ap.parse_args()

    if args.all:
        if (
            args.n is not None
            or args.p is not None
        ):
            ap.error(
                "Use either --all or "
                "the pair --n/--p, not both."
            )

        cells = [
            (n, p)
            for n in N_GRID
            for p in P_GRID
        ]

    else:
        if (
            args.n is None
            or args.p is None
        ):
            ap.error(
                "Specify both --n and --p, "
                "or use --all."
            )

        cells = [
            (
                int(args.n),
                int(args.p),
            )
        ]

    if args.reps < 1:
        ap.error(
            "--reps must be at least 1."
        )

    if (
        args.max_new is not None
        and args.max_new < 1
    ):
        ap.error(
            "--max-new must be at least 1."
        )

    args.outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for n, p in cells:
        run_cell(
            n=n,
            p=p,
            target_reps=int(
                args.reps
            ),
            R=int(
                args.R
            ),
            B=int(
                args.B
            ),
            max_new=args.max_new,
            outdir=args.outdir,
        )

    refresh_all_summary(
        args.outdir
    )

    print(
        "\nAggregate summary:\n"
        f"  {args.outdir / 'runtime_summary_all.csv'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
