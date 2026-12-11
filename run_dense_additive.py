"""Dense softmax with the additive decode: is exactness enough for design?

Why this arm exists
-------------------
The counterfactual evaluation found that the exact attribution does not
predict a substituent swap: sign accuracy 0.114 against 0.523 chance,
and 0.541 even where the support contains the edited atoms. The obvious
objection is sparsity. The support holds tens of contacts out of
~19,000, so it contains only 5.5% of edited atoms, and the conditioned
rows rest on a few hundred triples. A reviewer will say the attribution
was never asked about the substituent in the first place.

Dense softmax settles it. It keeps the additive decode, so
Prop. 1 (exact deletion) and Thm. 1 (Shapley equivalence) hold
identically, and it removes sparsity entirely: every pair carries
non-zero weight, so phi is non-zero for every atom and delta-hat is
never the empty sum. If this arm also fails the counterfactual test, the
claim is about exact attribution in general. If it passes, the claim
narrows to sparse bottlenecks and the abstract changes.

Either outcome is publishable; what is not publishable is leaving the
objection open.

What is held fixed
------------------
Everything except IB.SELECTION. Same encoders, width, folds, optimiser,
schedule, patience and seed as the h256 arm of run_kiba_final.py, so the
comparison is one factor. Note dense selection is memory-hungrier than
entmax because no pair is dropped, so BATCH_SIZE can be lowered with
--batch without affecting the comparison's logic (it does change the
optimisation slightly, which is why the default leaves it alone).

Cost, and why the default is not five folds
-------------------------------------------
Dense selection costs the same per epoch as entmax here, because
_pair_contributions already evaluates g over every pair and selection
only scales the result; nothing exploits the zeros. So a fold costs what
an h256 fold cost: about 16 minutes an epoch, early-stopping between 126
and 164 epochs, so 35 to 45 hours each. Five folds is over a week of GPU.

The question this arm answers does not need five. It asks whether a
dense, exact attribution can predict a substituent swap, and the sparse
arm answered that with a spread of 0.070 in sign accuracy across its
five folds. One dense checkpoint against 4,986 triples gives a clear
signal; two give a spread. Hence --folds 0 or --folds 0 1.

Usage
    python run_dense_additive.py --folds 0 1  # recommended: ~3 days
    python run_dense_additive.py              # all five, over a week
    python run_dense_additive.py --list
    python run_counterfactual.py --mmp results/mmp_kiba_test.csv \\
        --runs-glob "result/kiba/benchmark/fold*_dense"
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

from keepawake import keep_awake
from run_tune import BASE

LOCK = ".queue_dense.lock"
DATA = "kiba"
SEED = "2048"
CFG = "configs/IBDTA.yaml"
TAG = "dense"

# The one changed factor, plus the width the additive arm was tuned at.
ARM = ["IB.SELECTION", "softmax", "IB.DECODER", "additive",
       "IB.H_DIM", "256"]


def _alive(pid):
    if os.name == "nt":
        try:
            out = subprocess.check_output(
                ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                stderr=subprocess.DEVNULL, text=True)
            return str(pid) in out
        except Exception:
            return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except Exception:
        return True
    return True


def take_lock():
    """Single instance, as for the split queue and for the same reason.

    Its own lock file rather than the split queue's, so this arm and that
    one can run in sequence from a boot task without either refusing
    because the other is registered.
    """
    if os.path.exists(LOCK):
        try:
            info = json.load(open(LOCK))
            pid, started = int(info["pid"]), info.get("started", "?")
        except Exception:
            pid, started = None, "?"
        if pid and _alive(pid):
            print(f"  Another dense queue is running: pid {pid}, started "
                  f"{started}.\n  Watch it with `python progress.py "
                  f"--active`.")
            return False
        print(f"  Taking over a stale lock from pid {pid} (not running).")
    with open(LOCK, "w") as f:
        json.dump({"pid": os.getpid(),
                   "started": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
    return True


def drop_lock():
    try:
        if os.path.exists(LOCK):
            if int(json.load(open(LOCK)).get("pid", -1)) == os.getpid():
                os.remove(LOCK)
    except Exception:
        pass


def out_dir(out, fold):
    return os.path.join(out, DATA, f"benchmark/fold{fold}_{TAG}")


def is_done(out, fold):
    return os.path.exists(os.path.join(out_dir(out, fold),
                                       "test_metrics.json"))


def report(out):
    print(f"\n  Dense softmax, additive decode, KIBA canonical folds")
    print(f"  {'-' * 56}")
    print(f"  {'fold':<8}{'MSE':>10}{'CI':>8}{'support':>12}{'AFS':>9}")
    mses = []
    for f in range(5):
        p = os.path.join(out_dir(out, f), "test_metrics.json")
        if not os.path.exists(p):
            print(f"  {f:<8}{'pending':>10}")
            continue
        m = json.load(open(p))
        mses.append(m["mse"])
        print(f"  {f:<8}{m['mse']:>10.4f}{m['ci']:>8.3f}"
              f"{m.get('support', float('nan')):>12.1f}"
              f"{m.get('afs', float('nan')):>9.3f}")
    if len(mses) > 1:
        sd = statistics.stdev(mses)
        print(f"\n  mean {statistics.mean(mses):.4f} +/- {sd:.4f}"
              f"   over {len(mses)} folds")
    if len(mses) == 5:
        print("\n  Next: the counterfactual on these checkpoints. Every atom\n"
              "  now carries non-zero attribution, so delta-hat is never an\n"
              "  empty sum and the sparsity objection does not apply.\n"
              "    python run_counterfactual.py --mmp "
              "results/mmp_kiba_test.csv \\\n"
              "        --runs-glob \"result/kiba/benchmark/fold*_dense\"")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="./result")
    ap.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--batch", type=int, default=None,
                    help="lower if dense selection runs out of memory")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--log", default="dense_log.txt")
    args = ap.parse_args()

    if args.list:
        report(args.out)
        return
    if not take_lock():
        return
    keep_awake()

    todo = [f for f in args.folds if not is_done(args.out, f)]
    print(f"  Dense softmax + additive decode, seed {SEED}")
    print(f"  {len(args.folds) - len(todo)}/{len(args.folds)} done, "
          f"{len(todo)} to go")
    if not todo:
        report(args.out)
        return

    for i, f in enumerate(todo, 1):
        over = list(ARM)
        if args.batch:
            over += ["SOLVER.BATCH_SIZE", str(args.batch)]
        cmd = [sys.executable, "train_ib.py", "--cfg", CFG,
               "--data", DATA, "--split", f"benchmark/fold{f}",
               "--tag", TAG,
               "--set", "RESULT.OUTPUT_DIR", args.out,
               *BASE, *over,
               "SOLVER.PATIENCE", str(args.patience),
               "SOLVER.SEED", SEED]
        print(f"\n{'=' * 68}\n  dense  fold {f}   ({i} of {len(todo)})"
              f"\n{'=' * 68}", flush=True)
        t = time.time()
        rc = subprocess.call(cmd)
        dt = time.time() - t
        if rc != 0:
            print(f"  fold {f} FAILED (exit {rc}); continuing",
                  file=sys.stderr, flush=True)
            continue
        print(f"  fold {f} finished in {int(dt // 3600)}h"
              f"{int((dt % 3600) // 60):02d}m", flush=True)
        with open(args.log, "a") as fh:
            fh.write(f"dense\tfold{f}\t{dt:.0f}\n")

    report(args.out)


if __name__ == "__main__":
    try:
        main()
    finally:
        drop_lock()
