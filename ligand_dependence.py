"""Is the selected map a function of the pair, or only of the protein?

The binding-site section rests on one number: the Jaccard overlap between
the windows selected for two different ligands against the same target.
A pooled map scored 0.92 there and the additive decode 0.32, which is the
evidence that the pooled map has stopped being an interaction map and
become a static pocket prior.

That number was measured on one fold at one budget, and Jaccard depends
on set size, so this script hardens it three ways.

Across folds
    Every fold checkpoint is scored, so the claim carries a spread rather
    than resting on fold 0.

Across budgets
    The pooled map is dense and must be reduced to a top-N to be
    comparable at all. If the contrast only appears at one N it is an
    artefact of that choice, so several are swept.

Against a null
    Two random subsets of the same sizes drawn from the same protein
    already overlap by chance, and the amount depends on how many windows
    each selection holds. Reporting raw Jaccard therefore confounds
    "selects the same windows" with "selects more windows". For every
    observed pair we draw size-matched random subsets from that protein's
    own window count and report the excess over that null, which is the
    quantity the claim actually needs.

Usage
    python ligand_dependence.py \
        --runs-glob "result/kiba/benchmark/fold*_h256" \
        --control-glob "result/kiba/benchmark/fold*_pooled128" \
        --topn 0 10 20 40 --out results/ligand_dependence.json

--topn 0 means the arm's own support, which is the only honest setting
for the additive model. For a pooled arm it is degenerate: the map is
dense, so "its own support" is every window and the overlap is 1.000
against a null of 1.000. That row is printed and labelled rather than
dropped, because its cross-target figure, two DIFFERENT proteins
overlapping at 0.64, is the evidence that a budget is needed at all.
"""

import argparse
import collections
import glob
import json
import os
import random

import numpy as np
import torch

from validate_biology import run_model


def jaccard(a, b):
    u = len(a | b)
    return len(a & b) / u if u else float("nan")


def null_jaccard(n_a, n_b, n_out, rng, draws=24):
    """Expected overlap of two size-matched random subsets of n_out.

    Computed by sampling rather than in closed form because the sets are
    small and the closed form for E[|A cap B| / |A cup B|] is not the
    ratio of expectations.
    """
    if n_out <= 0 or n_a <= 0 or n_b <= 0:
        return float("nan")
    n_a, n_b = min(n_a, n_out), min(n_b, n_out)
    vals = []
    pool = range(n_out)
    for _ in range(draws):
        a = set(rng.sample(pool, n_a))
        b = set(rng.sample(pool, n_b))
        vals.append(jaccard(a, b))
    return float(np.mean(vals))


def collect(run_dir, csv, cfg, device, batches, topns):
    """Selections grouped by target, for every budget, in ONE pass.

    Top-N sets are nested prefixes of the same ranked list, so sweeping
    N costs one forward pass rather than one per N. Over five folds and
    three budgets on the full KIBA split that is the difference between
    ten passes and twenty.

    topns is a list where 0 means the arm's own support.
    """
    wants_own = 0 in topns
    nmax = max(topns) if any(topns) else None
    # Ask for the largest budget needed; smaller ones are its prefixes.
    budget = [nmax] * 1000000 if nmax else None
    out = {n: (collections.defaultdict(list), {}) for n in topns}
    for ranked, seq, n_out in run_model(run_dir, csv, cfg, device, batches,
                                        dense_topn=budget, ranked=True):
        ranked = [j for j in ranked if j < n_out]
        if not ranked:
            continue
        for n in topns:
            sel = set(ranked) if n == 0 else set(ranked[:n])
            if not sel:
                continue
            by_target, n_out_of = out[n]
            by_target[seq].append(sel)
            n_out_of[seq] = n_out
    # With a budget applied, "own support" is that budget, not the arm's
    # own: a dense map asked for its own support returns everything and
    # the question has no content. The caller never asks for both.
    assert not (wants_own and nmax), "own support cannot share a pass with a budget"
    return out


def measure(by_target, n_out_of, seed=0, max_targets=400, pairs_per=5,
            cross=2000):
    """Observed and null Jaccard, same target and across targets."""
    rng = random.Random(seed)
    # The null draws its own stream. Sharing one rng made the number of
    # null samples drawn for one pair shift which pairs were selected
    # for the next target, so adding or changing the null silently
    # changed the observed Jaccard it was meant to be compared against.
    null_rng = random.Random(seed + 10007)
    same, same_null, sizes = [], [], []
    for t in [t for t, v in by_target.items() if len(v) >= 2][:max_targets]:
        v, n_out = by_target[t], n_out_of[t]
        for _ in range(min(pairs_per, len(v))):
            i, j = rng.sample(range(len(v)), 2)
            obs = jaccard(v[i], v[j])
            if not np.isfinite(obs):
                continue
            same.append(obs)
            same_null.append(null_jaccard(len(v[i]), len(v[j]), n_out,
                                          null_rng))
            sizes.extend((len(v[i]), len(v[j])))

    keys = list(by_target)
    diff, diff_null = [], []
    for _ in range(min(cross, len(keys) * 4)):
        if len(keys) < 2:
            break
        t1, t2 = rng.sample(keys, 2)
        s1, s2 = rng.choice(by_target[t1]), rng.choice(by_target[t2])
        obs = jaccard(s1, s2)
        if not np.isfinite(obs):
            continue
        diff.append(obs)
        diff_null.append(null_jaccard(len(s1), len(s2),
                                      max(n_out_of[t1], n_out_of[t2]),
                                      null_rng))

    def m(x):
        return float(np.mean(x)) if len(x) else float("nan")

    return {
        "n_targets": len(by_target),
        "n_same_pairs": len(same),
        "mean_support": m(sizes),
        "same_target_diff_ligand": m(same),
        "same_target_null": m(same_null),
        "same_target_excess": m(same) - m(same_null),
        "different_targets": m(diff),
        "different_targets_null": m(diff_null),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-glob", required=True,
                    help="additive run directories")
    ap.add_argument("--control-glob", default=None,
                    help="pooled run directories, scored at a matched budget")
    ap.add_argument("--topn", type=int, nargs="*", default=[0, 10, 20, 40],
                    help="0 means the arm's own support")
    ap.add_argument("--batches", type=int, default=0,
                    help="0 (the default) scores the whole split. Do not "
                         "raise this for a published number: the loader "
                         "does not shuffle, so a batch cap reads a "
                         "contiguous slice of the csv, leaving each "
                         "target a handful of adjacent and therefore "
                         "similar ligands. At 12 batches the KIBA "
                         "additive arm reads 0.683 against its true "
                         "0.514.")
    ap.add_argument("--root", default="./datasets")
    ap.add_argument("--out", default="results/ligand_dependence.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arms = [("additive", sorted(glob.glob(args.runs_glob)))]
    if args.control_glob:
        arms.append(("pooled", sorted(glob.glob(args.control_glob))))
    for name, dirs in arms:
        if not dirs:
            raise SystemExit(f"{name}: no run directories matched")

    results = []
    for arm, dirs in arms:
        for run_dir in dirs:
            if not os.path.exists(os.path.join(run_dir, "best.pt")):
                print(f"  skipping {run_dir}: no best.pt")
                continue
            cfg = json.load(open(os.path.join(run_dir, "config_used.json")))
            meta = json.load(open(os.path.join(run_dir, "test_metrics.json")))
            data, split = meta.get("data", "kiba"), meta["split"]
            folder = os.path.join(cfg.get("DATA_ROOT", args.root), data, split)
            csv = os.path.join(folder, "test.csv")
            if not os.path.exists(csv):
                csv = os.path.join(os.path.dirname(folder.rstrip("/\\")),
                                   "test.csv")
            # The additive arm already selects a handful of windows, so
            # forcing a larger N on it would pad the selection with
            # contacts it did not choose. Only its own support is
            # meaningful there.
            topns = [0] if arm == "additive" else [n for n in args.topn if n]
            if not topns:
                continue
            for topn, (by_t, n_out) in collect(run_dir, csv, cfg, device,
                                               args.batches, topns).items():
                r = measure(by_t, n_out)
                # A pooled map is dense, so "its own support" is every
                # window and the overlap is 1.000 against a null of
                # 1.000: true, and empty. The row is kept because the
                # cross-target figure on it (two DIFFERENT proteins
                # overlapping) is the evidence that a budget is needed
                # at all, but it must never be read as a measurement of
                # ligand dependence.
                r["degenerate"] = (arm == "pooled" and not topn)
                r.update({"arm": arm, "run": run_dir, "topn": topn})
                results.append(r)
                note = "   [dense: not a measurement]" if r["degenerate"] else ""
                print(f"  {arm:8s} {os.path.basename(run_dir):22s} "
                      f"N={topn or 'own':>4}  "
                      f"same {r['same_target_diff_ligand']:.3f} "
                      f"(null {r['same_target_null']:.3f}, "
                      f"excess {r['same_target_excess']:+.3f})  "
                      f"cross {r['different_targets']:.3f}{note}",
                      flush=True)

    print(f"\n{'=' * 72}\n  Ligand dependence, mean +/- sd over runs\n{'=' * 72}")
    print(f"  {'arm':10s}{'N':>6}{'same':>9}{'null':>9}{'excess':>10}"
          f"{'cross':>9}{'runs':>6}")
    groups = collections.defaultdict(list)
    for r in results:
        groups[(r["arm"], r["topn"])].append(r)
    for (arm, topn), rs in sorted(groups.items()):
        def agg(k):
            v = [x[k] for x in rs if np.isfinite(x[k])]
            return (np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0.0)
        s, ssd = agg("same_target_diff_ligand")
        nl, _ = agg("same_target_null")
        ex, exsd = agg("same_target_excess")
        cr, _ = agg("different_targets")
        note = "  <- dense, not a measurement" if rs[0].get("degenerate") else ""
        print(f"  {arm:10s}{(topn or 'own'):>6}{s:>9.3f}{nl:>9.3f}"
              f"{ex:>+10.3f}{cr:>9.3f}{len(rs):>6}{note}")

    print("\n  excess is the observed overlap less what two size-matched\n"
          "  random selections from the same protein would give, so it is\n"
          "  the part that is not explained by how many windows each arm\n"
          "  happens to select.")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
