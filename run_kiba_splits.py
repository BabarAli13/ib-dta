"""KIBA cold-drug and scaffold: the regimes Davis cannot ask about.

Why this exists
---------------
Davis has 68 compounds, every one with a distinct Bemis-Murcko scaffold.
Holding out 14 of them leaves 54 to learn chemistry from, which is why
cold-drug there returns r^2 = -0.16 and why its scaffold split is
byte-identical to its cold-drug split. Neither result says anything about
the architecture; both say Davis is too small to ask.

KIBA has 2,068 compounds over 1,160 scaffolds, so both questions have
content there. The limitations section already says this is where they
should be asked, and until now the paper did not ask them.

Both arms are run, because a cold-start number for one decoder alone
cannot say whether the bottleneck helps or hurts when the chemistry is
unseen. The stability study found the bottleneck behaving like a
regulariser on KIBA, costing accuracy when data is scarce and supplying
it when it is not; a cold split is the sharpest test of that reading,
since it is the regime where a constraint should pay.

Arms are interleaved by regime, so stopping at any point leaves matched
pairs rather than one complete arm and one empty one.

Usage
    python splits.py --csv datasets/kiba/full.csv --out datasets/kiba
    python run_kiba_splits.py --hours 11
    python run_kiba_splits.py --list
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

LOCK = ".queue.lock"


def _alive(pid):
    """Is this pid still running? Windows and POSIX."""
    if os.name == "nt":
        try:
            out = subprocess.check_output(
                ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                stderr=subprocess.DEVNULL, text=True)
            return str(pid) in out
        except Exception:
            return True          # cannot tell: assume alive, refuse to run
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except Exception:
        return True
    return True


def take_lock():
    """Refuse to run a second copy of this queue.

    A boot-time scheduled task and a hand-started run are now both
    normal, so two of them meeting is a matter of time. They would train
    the same directory and overwrite each other's last.pt, and the damage
    looks exactly like a corrupted checkpoint: resumable, loadable, and
    carrying weights from neither run. That already cost this project one
    KIBA fold.

    A lock whose owner has died is taken over, because the common case
    here is a power cut, which leaves the file behind with no process.
    """
    if os.path.exists(LOCK):
        try:
            info = json.load(open(LOCK))
            pid, started = int(info["pid"]), info.get("started", "?")
        except Exception:
            pid, started = None, "?"
        if pid and _alive(pid):
            print(f"  Another queue is already running: pid {pid}, started "
                  f"{started}.\n  Watch it with `python progress.py "
                  f"--active` instead of starting a second one.\n  If you "
                  f"are certain it is dead, delete {LOCK} and rerun.")
            return False
        print(f"  Taking over a stale lock from pid {pid} (not running).")
    with open(LOCK, "w") as f:
        json.dump({"pid": os.getpid(),
                   "started": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
    return True


def drop_lock():
    try:
        if os.path.exists(LOCK):
            info = json.load(open(LOCK))
            if int(info.get("pid", -1)) == os.getpid():
                os.remove(LOCK)
    except Exception:
        pass

from keepawake import keep_awake
# BASE carries the epoch ceiling and patience every other runner uses, so
# importing it is what keeps this queue comparable with the benchmark
# folds rather than quietly training under a different schedule.
from run_tune import BASE

DATA = "kiba"
SEED = "2048"
CFG = "configs/IBDTA.yaml"
SPLITS = ["cold_drug", "scaffold"]

# The same two arms as the benchmark folds, so the numbers are comparable
# with Table "controlled" rather than being a separate experiment.
ARMS = [
    ("h256", ["IB.DECODER", "additive", "IB.H_DIM", "256"]),
    ("pooled128", ["IB.DECODER", "pooled", "IB.H_DIM", "128"]),
]


def out_dir(out, split, tag):
    return os.path.join(out, DATA, f"{split}_{tag}")


def is_done(out, split, tag):
    return os.path.exists(os.path.join(out_dir(out, split, tag),
                                       "test_metrics.json"))


def _hms(s):
    s = int(s)
    return f"{s // 3600}h{(s % 3600) // 60:02d}m"


def report(out):
    print(f"\n  KIBA split regimes, both arms\n  {'-' * 62}")
    print(f"  {'split':<12}{'arm':<12}{'MSE':>9}{'CI':>8}{'r2':>8}"
          f"{'support':>10}")
    rows = {}
    for sp in SPLITS:
        for tag, _ in ARMS:
            p = os.path.join(out_dir(out, sp, tag), "test_metrics.json")
            if not os.path.exists(p):
                print(f"  {sp:<12}{tag:<12}{'pending':>9}")
                continue
            m = json.load(open(p))
            rows[(sp, tag)] = m
            print(f"  {sp:<12}{tag:<12}{m['mse']:>9.4f}{m['ci']:>8.3f}"
                  f"{m.get('r2', float('nan')):>8.2f}"
                  f"{m.get('support', float('nan')):>10.1f}")

    # The comparison the paper needs: how much each arm degrades from its
    # own benchmark number, rather than the absolute cold-start score.
    # A regulariser should lose less here, and that is a claim about the
    # ratio, not about which arm is lower.
    print(f"\n  degradation against the same arm's benchmark mean")
    base = {}
    for tag, _ in ARMS:
        vals = []
        for f in range(5):
            p = os.path.join(out, DATA, f"benchmark/fold{f}_{tag}",
                             "test_metrics.json")
            if os.path.exists(p):
                vals.append(json.load(open(p))["mse"])
        if vals:
            base[tag] = statistics.mean(vals)
    if not base:
        print("    benchmark folds not found; run run_kiba_final.py first")
        return
    for sp in SPLITS:
        for tag, _ in ARMS:
            if (sp, tag) in rows and tag in base:
                m = rows[(sp, tag)]["mse"]
                print(f"    {sp:<12}{tag:<12}{m:.4f} vs {base[tag]:.4f}"
                      f"   x{m / base[tag]:.2f}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="./result")
    ap.add_argument("--hours", type=float, default=0.0)
    ap.add_argument("--est", type=float, default=12.0,
                    help="hours a run is assumed to take until one has "
                         "been measured for that arm")
    ap.add_argument("--only", nargs="*", default=None,
                    help="restrict to these arms")
    ap.add_argument("--splits", nargs="*", default=None,
                    help="restrict to these regimes")
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--log", default="kiba_splits_log.txt")
    args = ap.parse_args()

    splits = args.splits or SPLITS
    arms = [a for a in ARMS if not args.only or a[0] in args.only]

    if args.list:
        report(args.out)
        return

    for sp in splits:
        d = os.path.join("datasets", DATA, sp)
        if not os.path.isdir(d):
            raise SystemExit(
                f"missing {d}. Build the regimes first:\n"
                f"  python splits.py --csv datasets/{DATA}/full.csv "
                f"--out datasets/{DATA}")

    if not take_lock():
        return
    keep_awake()
    jobs = [(sp, tag, over) for sp in splits for tag, over in arms
            if not is_done(args.out, sp, tag)]
    total = len(splits) * len(arms)
    print(f"  KIBA split regimes, seed {SEED}")
    print(f"  {total - len(jobs)}/{total} runs done, {len(jobs)} to go")
    if not jobs:
        report(args.out)
        return

    deadline = time.time() + args.hours * 3600 if args.hours else None
    est = {tag: args.est * 3600 for tag, _ in ARMS}
    # True until that arm has finished one run here. Before then `est` is
    # a guess, and refusing to start on a guess is how a queue spends a
    # whole session doing nothing: the first invocation declines because
    # the assumed length exceeds the budget, so no run ever completes and
    # the assumption is never replaced. train_ib.py checkpoints every
    # epoch and resumes from last.pt, so a run cut short by the deadline
    # costs the remainder of one epoch, not the run.
    guessed = {tag: True for tag, _ in ARMS}
    for i, (sp, tag, over) in enumerate(jobs, 1):
        if deadline and guessed[tag] and (deadline - time.time()) < est[tag]:
            print(f"  {tag}: no run has been timed yet, so the "
                  f"{est[tag] / 3600:.0f}h estimate is a guess. Starting "
                  f"anyway; it resumes if the deadline cuts it short.",
                  flush=True)
        elif deadline and (deadline - time.time()) < est[tag]:
            print(f"\n  {(deadline - time.time()) / 60:.0f} min left and a "
                  f"{tag} run needs about {est[tag] / 60:.0f} min. "
                  f"Stopping cleanly; rerun to continue.")
            break
        # train_ib.py takes a single --set of flat KEY VALUE pairs; it
        # has no --seed or --override flag, and passing them makes
        # argparse reject the whole command.
        cmd = [sys.executable, "train_ib.py", "--cfg", CFG,
               "--data", DATA, "--split", sp, "--tag", tag,
               "--set", "RESULT.OUTPUT_DIR", args.out,
               *BASE, *over,
               "SOLVER.PATIENCE", str(args.patience),
               "SOLVER.SEED", SEED]
        print(f"\n{'=' * 68}\n  {tag}  {sp}   ({i} of {len(jobs)})"
              f"\n{'=' * 68}", flush=True)
        t = time.time()
        rc = subprocess.call(cmd)
        dt = time.time() - t
        if rc != 0:
            print(f"  {tag} {sp} FAILED (exit {rc}); continuing",
                  file=sys.stderr, flush=True)
            continue
        est[tag], guessed[tag] = dt, False
        print(f"  {tag} {sp} finished in {_hms(dt)}", flush=True)
        with open(args.log, "a") as f:
            f.write(f"{tag}\t{sp}\t{dt:.0f}\n")

    report(args.out)


if __name__ == "__main__":
    try:
        main()
    finally:
        drop_lock()
