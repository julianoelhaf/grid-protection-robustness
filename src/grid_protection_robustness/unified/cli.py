"""grid-protection-robustness unified <command>

  plan       print fit counts per stage (optionally write the fit table)
  init       bind a run directory to the window caches, code and environment
  fit        run one fit (--key) or one shard of a queue file (--queue, --index)
  timings    write fit times and memory from the receipts
  summarize  fold scores, summaries and cross-task tables for one stage
  verify     recompute every score from the saved predictions
  smoke      init on the 20-episode smoke caches, run the smoke stage, summarize, verify
"""

import argparse
import os
from pathlib import Path

from . import protocol


def parser():
    main = argparse.ArgumentParser(prog="grid-protection-robustness unified",
                                   description=__doc__.split("\n\n")[0])
    sub = main.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--out", type=Path, help="Write all fits as CSV")
    init = sub.add_parser("init")
    init.add_argument("--caches", type=Path, required=True,
                      help="Directory with <ms>/x.npy, windows.csv and meta.json")
    init.add_argument("--windows", type=int, nargs="+", default=list(protocol.WINDOWS),
                      choices=protocol.WINDOWS)
    init.add_argument("--smoke", action="store_true", help="Caches hold the smoke episodes")
    fit = sub.add_parser("fit")
    which = fit.add_mutually_exclusive_group(required=True)
    which.add_argument("--key")
    which.add_argument("--queue", type=Path)
    fit.add_argument("--index", type=int, default=None,
                     help="Shard number (default: SLURM_ARRAY_TASK_ID)")
    fit.add_argument("--shard-size", type=int, default=1)
    fit.add_argument("--stop-after-min", type=float, default=None)
    fit.add_argument("--jobs", type=int, default=1)
    sub.add_parser("timings")
    for name in ("summarize", "verify"):
        command = sub.add_parser(name)
        command.add_argument("--stage", choices=protocol.STAGES, required=True)
    smoke = sub.add_parser("smoke")
    smoke.add_argument("--caches", type=Path, required=True)
    smoke.add_argument("--jobs", type=int, default=1)
    for command in (init, fit, sub.choices["timings"], sub.choices["summarize"],
                    sub.choices["verify"], smoke):
        command.add_argument("--run", type=Path, required=True)
    return main


def main(argv=None):
    args = parser().parse_args(argv)
    if getattr(args, "jobs", 1) < 1 or getattr(args, "shard_size", 1) < 1:
        raise SystemExit("--jobs and --shard-size must be positive")
    if args.command == "plan":
        for stage in protocol.STAGES:
            table = protocol.fits(stage)
            print(f"stage {stage}: {len(table)} fits ({table.model.value_counts().to_dict()})")
        print(f"grid: {len(protocol.cells())} window x restriction cells")
        if args.out:
            protocol.all_fits().to_csv(args.out, index=False)
        return 0

    from . import run

    if args.command == "init":
        bound = run.init(args.run, args.caches, tuple(args.windows), args.smoke)
        print(f"Bound {len(bound['caches'])} caches to {args.run}")
    elif args.command == "fit":
        if args.key:
            print(run.fit(args.run, args.key, args.jobs))
        else:
            index = args.index if args.index is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
            outcome = run.fit_queue(args.run, args.queue, index, args.shard_size, args.jobs,
                                    args.stop_after_min)
            counts = {k: list(outcome.values()).count(k) for k in ("fitted", "failed")}
            print(f"Shard {index}: {counts['fitted']} fitted, {counts['failed']} failed, "
                  f"{len(outcome)} handled")
            if counts["failed"]:
                return 1
    elif args.command == "timings":
        path = args.run / "timings.csv"
        run.timings(args.run).to_csv(path, index=False)
        print(path)
    elif args.command == "summarize":
        print(run.write_summary(args.run, args.stage))
    elif args.command == "verify":
        report = run.verify(args.run, args.stage)
        print(f"Verified {report['fits']} fits of stage {args.stage}")
    elif args.command == "smoke":
        run.init(args.run, args.caches, smoke=True)
        table, _ = run.receipts(args.run, "smoke")
        for fit_key in table.key:
            run.fit(args.run, fit_key, args.jobs)
        print(run.write_summary(args.run, "smoke"))
        run.verify(args.run, "smoke")
        print(f"Smoke run complete: {len(table)} fits verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
