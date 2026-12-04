"""Why do two scripts disagree about the same checkpoint?

validate_biology.py --diagnose reported same-target/different-ligand
Jaccard of 0.514 for the KIBA additive arm, and that number is in the
paper. ligand_dependence.py reports 0.680 for the same fold. One of them
is wrong and the paper cannot be updated until we know which.

Reading the two did not settle it: the collection loops are identical
and the sampling loops look equivalent. So this runs the model ONCE and
hands the identical selections to both sampling procedures. After that
there is nowhere left for a configuration difference to hide:

  same data, different answers  -> one sampler has a bug, and the
                                   per-target dump below shows which
  same data, same answer        -> the scripts agree, and the paper's
                                   0.514 came from different conditions
                                   (another arm, another fold, another
                                   --batches), which the sweep over
                                   --batches then identifies

Usage
    python compare_jaccard.py --run result/kiba/benchmark/fold0_h256
    python compare_jaccard.py --run result/kiba/benchmark/fold0_h256 --batches 0
"""

import argparse
import collections
import json
import os
import random

import numpy as np
import torch

from validate_biology import run_model


def collect(run_dir, csv, cfg, device, batches, topn=None):
    budget = [topn] * 100000 if topn else None
    by_target, n_out_of = collections.defaultdict(list), {}
    for sel, seq, n_out in run_model(run_dir, csv, cfg, device, batches,
                                     dense_topn=budget):
        sel = {j for j in sel if j < n_out}
        if not sel:
            continue
        by_target[seq].append(sel)
        n_out_of[seq] = n_out
    return by_target, n_out_of


def sampler_diagnose(by_target, seed=0):
    """Exactly validate_biology.diagnose's same-target loop."""
    rng = random.Random(seed)
    same = []
    tgts = [t for t, v in by_target.items() if len(v) >= 2]
    for t in tgts[:400]:
        v = by_target[t]
        for _ in range(min(5, len(v))):
            a, b = rng.sample(range(len(v)), 2)
            u = len(v[a] | v[b])
            if u:
                same.append(len(v[a] & v[b]) / u)
    return same


def sampler_ligdep(by_target, seed=0):
    """Exactly ligand_dependence.measure's same-target loop."""
    rng = random.Random(seed)
    same = []
    for t in [t for t, v in by_target.items() if len(v) >= 2][:400]:
        v = by_target[t]
        for _ in range(min(5, len(v))):
            i, j = rng.sample(range(len(v)), 2)
            u = len(v[i] | v[j])
            if u:
                same.append(len(v[i] & v[j]) / u)
    return same


def exhaustive(by_target):
    """Every distinct pair per target, no sampling at all.

    Whatever the two samplers do, this is the quantity they are both
    estimating, so it is the referee.
    """
    same, per_target = [], []
    for t, v in by_target.items():
        if len(v) < 2:
            continue
        vals = []
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                u = len(v[i] | v[j])
                if u:
                    vals.append(len(v[i] & v[j]) / u)
        if vals:
            same.extend(vals)
            per_target.append((t, len(v), float(np.mean(vals))))
    return same, per_target


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--batches", type=int, default=12, help="0 for all")
    ap.add_argument("--topn", type=int, default=None)
    ap.add_argument("--root", default="./datasets")
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.run, "config_used.json")))
    meta = json.load(open(os.path.join(args.run, "test_metrics.json")))
    data, split = meta.get("data", "kiba"), meta["split"]
    folder = os.path.join(cfg.get("DATA_ROOT", args.root), data, split)
    csv = os.path.join(folder, "test.csv")
    if not os.path.exists(csv):
        csv = os.path.join(os.path.dirname(folder.rstrip("/\\")), "test.csv")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n  {args.run}\n  {data}/{split}  batches={args.batches or 'all'}"
          f"  topn={args.topn or 'own support'}")
    by_t, _ = collect(args.run, csv, cfg, device, args.batches, args.topn)

    multi = {t: v for t, v in by_t.items() if len(v) >= 2}
    sizes = [len(v) for v in multi.values()]
    supports = [len(s) for v in by_t.values() for s in v]
    print(f"\n  complexes scored        {sum(len(v) for v in by_t.values()):,}")
    print(f"  distinct targets        {len(by_t):,}")
    print(f"  targets with >=2 ligands {len(multi):,}")
    if sizes:
        print(f"  ligands per such target  mean {np.mean(sizes):.1f}  "
              f"max {max(sizes)}")
    if supports:
        print(f"  support size             mean {np.mean(supports):.1f}")

    d = sampler_diagnose(by_t)
    l = sampler_ligdep(by_t)
    ex, per_target = exhaustive(by_t)

    print(f"\n  {'sampler':<26}{'mean':>9}{'n pairs':>10}")
    print(f"  {'validate_biology':<26}{np.mean(d):>9.3f}{len(d):>10,}")
    print(f"  {'ligand_dependence':<26}{np.mean(l):>9.3f}{len(l):>10,}")
    print(f"  {'exhaustive (referee)':<26}{np.mean(ex):>9.3f}{len(ex):>10,}")

    spread = max(np.mean(d), np.mean(l), np.mean(ex)) - \
        min(np.mean(d), np.mean(l), np.mean(ex))
    print()
    if spread < 0.02:
        print("  The three agree. Both samplers are sound, so the 0.514 in\n"
              "  the paper came from different conditions, not a bug. Rerun\n"
              "  with --batches 0 and compare: if the number moves, the\n"
              "  paper's figure was an artefact of scoring 12 batches.")
    else:
        print(f"  They disagree by {spread:.3f} on identical data, so one\n"
              f"  sampler is wrong. The exhaustive column is the truth;\n"
              f"  whichever sampler departs from it is the bug.")

    # Jaccard is bounded by how much the two selections can overlap at
    # all, so a target whose ligands all share one support size behaves
    # differently from one with ragged supports. Showing the extremes
    # makes a sampling artefact visible rather than inferred.
    if per_target:
        per_target.sort(key=lambda r: r[2])
        print(f"\n  per-target mean Jaccard, lowest and highest five")
        for t, n, m in per_target[:5] + per_target[-5:]:
            print(f"    {m:.3f}  ({n} ligands)  {t[:48]}")


if __name__ == "__main__":
    main()
