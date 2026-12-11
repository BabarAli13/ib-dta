"""Where does a catastrophic MSE actually come from?

The pooled decoder returned MSE 2856 with CI 0.698 on KIBA scaffold,
against 0.6514 and CI 0.681 for the additive arm. A squared error is
dominated by its worst cases, so that number can describe two completely
different models:

  a uniformly broken one, every prediction far from its label, or
  an almost-correct one with a few predictions off the scale.

CI 0.698 says the second, because a uniformly broken model cannot rank.
This script measures which, so the paper can state it rather than imply
it: the residual distribution, the MSE recomputed with the worst cases
removed, and how far the predictions range outside the label's own span.

    python residual_profile.py --runs result/kiba/scaffold_pooled128 \
                                      result/kiba/scaffold_h256

Reports for each run, and a trimmed MSE that says how much of the total
sits in how few predictions.
"""

import argparse
import json
import math
import os

import numpy as np
import pandas as pd
import torch

from train_ib import make_loader
from models_ib import IBDTA


@torch.no_grad()
def predictions(run_dir, root, device, split_override=None):
    cfg_path = os.path.join(run_dir, "config_used.json")
    if not os.path.exists(cfg_path):
        raise SystemExit(f"{run_dir}: no config_used.json")
    cfg = json.load(open(cfg_path))
    meta_path = os.path.join(run_dir, "test_metrics.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    data = meta.get("data") or cfg.get("DATA", {}).get("NAME") or "kiba"
    split = split_override or meta.get("split")
    if not split:
        # Fall back to the directory name, which is <split>_<tag>.
        split = os.path.basename(run_dir).rsplit("_", 1)[0]

    csv = os.path.join(cfg.get("DATA_ROOT", root), data, split, "test.csv")
    if not os.path.exists(csv):
        csv = os.path.join(cfg.get("DATA_ROOT", root), data, "test.csv")
    if not os.path.exists(csv):
        raise SystemExit(f"{run_dir}: cannot find a test csv for {data}/{split}")

    state = torch.load(os.path.join(run_dir, "best.pt"), map_location=device)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model = IBDTA(cfg).to(device)
    model.load_state_dict(state)
    model.eval()

    loader = make_loader(pd.read_csv(csv), cfg, shuffle=False, verbose=False)
    yh, yt = [], []
    for nf, adj, nm, tok, pl, y in loader:
        out = model(nf.to(device), adj.to(device), nm.to(device),
                    tok.to(device), pl.to(device))
        pred = out[0] if isinstance(out, (tuple, list)) else out
        yh.append(pred.reshape(-1).float().cpu().numpy())
        yt.append(y.reshape(-1).float().cpu().numpy())
    return np.concatenate(yh), np.concatenate(yt), f"{data}/{split}"


def profile(yh, yt):
    err = yh - yt
    sq = err ** 2
    n = len(err)
    order = np.argsort(sq)[::-1]          # worst first
    total = float(sq.sum())

    out = {
        "n": n,
        "mse": total / n,
        "median_abs_err": float(np.median(np.abs(err))),
        "p90_abs_err": float(np.percentile(np.abs(err), 90)),
        "p99_abs_err": float(np.percentile(np.abs(err), 99)),
        "max_abs_err": float(np.abs(err).max()),
        "pred_min": float(yh.min()), "pred_max": float(yh.max()),
        "label_min": float(yt.min()), "label_max": float(yt.max()),
        "n_outside_label_range": int(((yh < yt.min() - 1) |
                                      (yh > yt.max() + 1)).sum()),
    }
    # How concentrated is the error? If dropping a handful of predictions
    # collapses the MSE, the model is not uniformly broken and the
    # headline number is describing its worst few outputs.
    for k in (1, 5, 10, 50, 100):
        if k < n:
            keep = order[k:]
            out[f"mse_drop_{k}"] = float(sq[keep].sum() / len(keep))
            out[f"share_top_{k}"] = float(sq[order[:k]].sum() / total) \
                if total > 0 else float("nan")
    out["mse_trim_1pct"] = float(
        sq[order[max(1, n // 100):]].mean())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--root", default="./datasets")
    ap.add_argument("--out", default="results/residual_profile.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    for run in args.runs:
        yh, yt, what = predictions(run, args.root, device)
        p = profile(yh, yt)
        p.update({"run": run, "data_split": what})
        results.append(p)

        print(f"\n{'=' * 70}\n  {run}   ({what})\n{'=' * 70}")
        print(f"  predictions                 {p['n']:,}")
        print(f"  MSE                         {p['mse']:.4f}")
        print(f"  median |error|              {p['median_abs_err']:.4f}")
        print(f"  90th pct |error|            {p['p90_abs_err']:.4f}")
        print(f"  99th pct |error|            {p['p99_abs_err']:.4f}")
        print(f"  worst |error|               {p['max_abs_err']:.4f}")
        print(f"  prediction range            "
              f"[{p['pred_min']:.2f}, {p['pred_max']:.2f}]")
        print(f"  label range                 "
              f"[{p['label_min']:.2f}, {p['label_max']:.2f}]")
        print(f"  predictions outside labels  {p['n_outside_label_range']:,}")
        print(f"\n  MSE with the worst k predictions removed")
        for k in (1, 5, 10, 50, 100):
            if f"mse_drop_{k}" in p:
                print(f"    k={k:<5} MSE {p[f'mse_drop_{k}']:>12.4f}"
                      f"   (those k hold {p[f'share_top_{k}']:>6.1%} "
                      f"of the total squared error)")
        print(f"    1% trimmed  MSE {p['mse_trim_1pct']:>12.4f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
