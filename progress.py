"""What is training right now, how far along, and is it still alive?

    python progress.py
    python progress.py --watch
    python progress.py --filter kiba

Open a fresh terminal and run it; nothing needs to have been started from
this window. It reads the run directories under --root, so it works while
a job is running, after it has finished, and after a reboot.

Why it reads last.pt
--------------------
history.csv is written when a run ends, so during a run it does not
exist. The live record is last.pt, which train_ib.py rewrites after every
epoch with the epoch number and the full history. That write is atomic (a
temp file, fsync, then rename), so reading it while training continues is
safe.

The column that matters most is AGE: how long since last.pt was last
written. Compared against the mean epoch time it answers the question
this project has had to ask too often, which is whether a run is working
or has quietly stopped. A machine that has lost power, suspended its GPU
or been killed leaves a run that looks exactly like a running one to
every other check.
"""

import argparse
import glob
import json
import math
import os
import time

import torch


def _fmt(seconds):
    if seconds is None or not math.isfinite(seconds):
        return "--"
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}"
    if seconds < 48 * 3600:
        return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"
    # Past two days the hours stop being readable: 742h59m is a month.
    return f"{seconds // 86400}d{(seconds % 86400) // 3600:02d}h"


def _load(path):
    """last.pt, tolerating a concurrent atomic rename."""
    for attempt in range(3):
        try:
            try:
                return torch.load(path, map_location="cpu", weights_only=False)
            except TypeError:
                # Older torch has no weights_only parameter.
                return torch.load(path, map_location="cpu")
        except Exception:
            if attempt == 2:
                return None
            time.sleep(0.4)
    return None


def _solver(run_dir, fallback_cfg=None, key="MAX_EPOCH"):
    """A SOLVER value for this run.

    config_used.json is written when a run ENDS, so an in-flight run has
    none and this is exactly when the number is wanted. Fall back to the
    configuration file the launcher passes, which carries the same
    SOLVER.MAX_EPOCH the run was started with.
    """
    # The config file is a LAST resort and can disagree with the run: the
    # shipped yaml says MAX_EPOCH 50 while the launchers override it to
    # 250, so a bar drawn from the file reads 22/50 for a run heading to
    # 250. train_ib.py now writes config_used.json before the first
    # epoch, so this fallback only matters for runs started before that.
    for path, nested in ((os.path.join(run_dir, "config_used.json"), True),
                         (fallback_cfg, False)):
        if not path or not os.path.exists(path):
            continue
        try:
            if path.endswith((".yaml", ".yml")):
                import yaml
                cfg = yaml.safe_load(open(path))
            else:
                cfg = json.load(open(path))
            solver = cfg.get("SOLVER")
            if isinstance(solver, dict) and solver.get(key):
                return int(solver[key])
            if cfg.get(f"SOLVER.{key}"):
                return int(cfg[f"SOLVER.{key}"])
        except Exception:
            continue
    return None


def read_run(run_dir, fallback_cfg=None):
    """Everything known about one run directory, finished or in flight."""
    r = {"dir": run_dir, "state": "pending", "epoch": None, "max_epoch": None,
         "best": None, "best_epoch": None, "age": None, "epoch_secs": None,
         "test": None, "support": None, "patience": None, "target": None,
         "early": False}

    done = os.path.join(run_dir, "test_metrics.json")
    if os.path.exists(done):
        try:
            m = json.load(open(done))
            r["state"] = "done"
            r["test"] = m.get("mse")
            r["support"] = m.get("support")
            r["age"] = time.time() - os.path.getmtime(done)
        except Exception:
            pass

    r["max_epoch"] = _solver(run_dir, fallback_cfg, "MAX_EPOCH")
    r["patience"] = _solver(run_dir, fallback_cfg, "PATIENCE")

    # A finished run deletes last.pt, so its epoch count and best score
    # come from history.csv instead. Without this every completed run
    # printed as a row of dashes, which is how this check managed to
    # show thirty-one finished runs and tell us nothing about any.
    hist_csv = os.path.join(run_dir, "history.csv")
    if r["state"] == "done" and os.path.exists(hist_csv):
        try:
            import csv
            with open(hist_csv, newline="") as fh:
                rows = list(csv.DictReader(fh))
            if rows:
                r["epoch"] = int(float(rows[-1]["epoch"]))
                vals = [float(x["val_mse"]) for x in rows
                        if x.get("val_mse") not in (None, "")]
                if vals:
                    r["best"] = min(vals)
                    r["best_epoch"] = 1 + vals.index(min(vals))
        except Exception:
            pass

    last = os.path.join(run_dir, "last.pt")
    if not os.path.exists(last):
        return r
    r["age"] = time.time() - os.path.getmtime(last)
    ck = _load(last)
    if ck is None:
        r["state"] = "unreadable" if r["state"] == "pending" else r["state"]
        return r

    r["epoch"] = ck.get("epoch")
    hist = ck.get("history") or []
    best = ck.get("best") or {}
    r["best_epoch"] = best.get("epoch")
    score = best.get("score")
    # The selection score is stored negated for regression, so that one
    # comparison direction serves both tasks. Undo it for display rather
    # than printing a negative MSE.
    if isinstance(score, (int, float)) and math.isfinite(score):
        r["best"] = -score if score <= 0 else score
    if len(hist) >= 2:
        secs = [h.get("secs") for h in hist if isinstance(h.get("secs"), (int, float))]
        if secs:
            r["epoch_secs"] = sum(secs[-5:]) / len(secs[-5:])
    if r["state"] != "done":
        r["state"] = "running"

    # Training stops when epoch - best_epoch >= patience, and every run
    # in this project has ended that way: between epochs 63 and 164 of a
    # 250 ceiling. An ETA to 250 is therefore not an estimate of anything.
    # The horizon below is the epoch the run stops at IF validation never
    # improves again, so it is a floor that recedes by one epoch each
    # time the best score does improve. Marked with * for that reason.
    if r["best_epoch"] and r["patience"]:
        stop = r["best_epoch"] + r["patience"]
        if r["max_epoch"] and stop < r["max_epoch"]:
            r["target"], r["early"] = stop, True
        else:
            r["target"] = r["max_epoch"]
    else:
        r["target"] = r["max_epoch"]
    return r


def bar(done, total, width=18):
    if not total or not done:
        return "." * width
    f = max(0.0, min(1.0, done / total))
    n = int(round(f * width))
    return "#" * n + "." * (width - n)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="./result")
    ap.add_argument("--filter", default=None,
                    help="only directories whose path contains this")
    ap.add_argument("--active", action="store_true",
                    help="hide finished runs, show only what is in flight")
    ap.add_argument("--watch", action="store_true",
                    help="refresh until interrupted")
    ap.add_argument("--every", type=int, default=60, help="--watch seconds")
    ap.add_argument("--cfg", default="configs/IBDTA.yaml",
                    help="where to read SOLVER.MAX_EPOCH for a run that "
                         "has not written config_used.json yet")
    args = ap.parse_args()

    while True:
        dirs = sorted({os.path.dirname(p) for p in
                       glob.glob(os.path.join(args.root, "**", "last.pt"),
                                 recursive=True)}
                      | {os.path.dirname(p) for p in
                         glob.glob(os.path.join(args.root, "**",
                                                "test_metrics.json"),
                                   recursive=True)})
        if args.filter:
            dirs = [d for d in dirs if args.filter in d.replace("\\", "/")]

        if args.watch:
            os.system("cls" if os.name == "nt" else "clear")
        print(f"  {time.strftime('%H:%M:%S')}   {len(dirs)} run(s) under "
              f"{args.root}" + (f"  filter={args.filter}" if args.filter else ""))

        if not dirs:
            print(f"\n  Nothing found. Either no run has written a "
                  f"checkpoint yet,\n  or they are under a different "
                  f"--root than {args.root}.")
            if not args.watch:
                return
            time.sleep(args.every)
            continue

        runs = [read_run(d, args.cfg) for d in dirs]
        live = [r for r in runs if r["state"] == "running"]
        if args.active:
            runs = [r for r in runs if r["state"] != "done"]

        print(f"\n  {'run':<38}{'state':<9}{'epoch':>10}{'progress':>20}"
              f"{'best val':>11}{'age':>10}{'ETA':>9}")
        for r in runs:
            name = r["dir"].replace("\\", "/")
            for pre in (args.root.replace("\\", "/").rstrip("/") + "/",):
                if name.startswith(pre):
                    name = name[len(pre):]
            ep, mx = r["epoch"], r["target"] or r["max_epoch"]
            eta = None
            if r["state"] == "running" and ep and mx and r["epoch_secs"]:
                eta = max(0, (mx - ep)) * r["epoch_secs"]
            epoch_col = (f"{ep}/{mx}" + ("*" if r["early"] else "")) if ep else "--"
            best_col = "--" if r["best"] is None else f"{r['best']:.4f}"
            print(f"  {name[:37]:<38}{r['state']:<9}{epoch_col:>10}"
                  f"{bar(ep, mx):>20}{best_col:>11}"
                  f"{_fmt(r['age']):>10}{_fmt(eta):>9}")

        fin = [r for r in runs if r["state"] == "done" and r["test"] is not None]
        if fin:
            # Named by dataset and split, not basename: fold0_h256 exists
            # under both davis and kiba and the two were indistinguishable.
            print(f"\n  finished runs, best test MSE")
            for r in sorted(fin, key=lambda x: x["dir"]):
                name = r["dir"].replace("\\", "/")
                pre = args.root.replace("\\", "/").rstrip("/") + "/"
                if name.startswith(pre):
                    name = name[len(pre):]
                sup = (f"{r['support']:>10.1f}"
                       if isinstance(r["support"], (int, float)) else f"{'--':>10}")
                print(f"    {name[:40]:<42}{r['test']:>8.4f}{sup}")

        # Health, not just position. An epoch that should take minutes and
        # has taken an hour is the failure this project keeps hitting, and
        # it is invisible to a check that only reports the epoch number.
        print()
        if any(r["early"] for r in runs if r["state"] == "running"):
            print("  * stops here if validation does not improve again; the"
                  " horizon moves out\n    by one epoch each time it does."
                  " Every finished run in this project\n    early-stopped"
                  " well before its ceiling.")
        if not live:
            print("  Nothing is training right now.")
        for r in live:
            age, es = r["age"], r["epoch_secs"]
            name = os.path.basename(r["dir"])
            if es and age > max(4 * es, 1800):
                print(f"  STALLED? {name}: last epoch wrote {_fmt(age)} ago, "
                      f"but epochs take about {_fmt(es)}.")
                print(f"           Check the training window, `nvidia-smi`, "
                      f"and Event Viewer for an unexpected shutdown.")
            elif age > 5400:
                print(f"  STALLED? {name}: nothing written for {_fmt(age)}.")
            else:
                print(f"  {name}: alive, last epoch {_fmt(age)} ago"
                      + (f", about {_fmt(es)} per epoch" if es else ""))

        if not args.watch:
            return
        time.sleep(args.every)


if __name__ == "__main__":
    main()
