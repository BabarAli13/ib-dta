"""Counterfactual evaluation on matched molecular pairs (Table tab:cf).

The deletion audit asks whether the model is self-consistent, which
Prop. 1 makes true by construction. This asks something no theorem
guarantees: whether the attribution tracks *physical reality*.

Design
------
Two compounds A and B share a scaffold and differ in one substituent, and
both are measured against the same target P. The measured change is

    delta_true = y(A,P) - y(B,P)

and the model predicts it from attribution alone, by summing the atom
marginals of the atoms that differ (Prop. 8, Prop. 9):

    delta_attr = sum_{i in A\\B} phi_i(A) - sum_{i in B\\A} phi_i(B)

Why no retraining is needed
---------------------------
Triples are restricted to pairs whose BOTH measurements fall in the
canonical independent test split, so every fold checkpoint has already
never seen them. This is what makes the experiment cheap: five existing
checkpoints give five measurements rather than five new training runs.

Three quantities, not one
-------------------------
    delta_attr  vs delta_true   does the attribution track reality
    delta_model vs delta_true   can the model predict the swap at all,
                                where delta_model = y_hat(A,P)-y_hat(B,P)
                                and no attribution is involved
    delta_attr  vs delta_model  how much of the model's own swap response
                                is carried by the differing atoms

The third is the honest one to watch. Exactness (Prop. 1) says deleting
those atoms' contacts moves the prediction by exactly delta_attr. It does
NOT say swapping a substituent does, because the encoders see the whole
molecule and the retained atoms' embeddings change too. A gap between the
second and third columns localises how much of the response lives in the
substituent rather than in the encoder's view of the rest.

Chance level
------------
The (A,B) ordering comes from an unordered combination, so sign is
arbitrary and chance is 50%. The majority-class rate is reported beside
the measurement rather than assumed.

Usage
-----
    python run_counterfactual.py --mmp results/mmp_kiba_test.csv \
        --runs-glob "result/kiba/benchmark/fold*_h256"

Run directories are <OUTPUT_DIR>/<data>/<split>_<tag>, and the tag is the
arm name from the launcher, NOT the decoder: run_kiba_final.py tags the
KIBA additive arm h256 and the pooled arm pooled128. Run with no matching
glob to have the trained runs listed.
"""

import argparse
import ast
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd
import torch

from encoders import MAX_ATOMS, MAX_PROTEIN_LEN, protein_to_ints, smiles_to_graph
from models_ib import IBDTA
from train_ib import load_cfg

# --------------------------------------------------------------------------
# Statistics without scipy. The lab machine has no scipy and adding a
# dependency to read five columns off a table is not worth it.
# --------------------------------------------------------------------------


def _pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    xc, yc = x - x.mean(), y - y.mean()
    d = math.sqrt(float((xc ** 2).sum()) * float((yc ** 2).sum()))
    return float((xc * yc).sum() / d) if d > 0 else float("nan")


def _rankdata(a):
    """Average ranks, ties shared, so Spearman matches scipy on ties."""
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), float)
    sorted_a = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def _spearman(x, y):
    return _pearson(_rankdata(x), _rankdata(y))


def score(pred, true, label=""):
    """Agreement between a predicted and a measured affinity change."""
    p = np.asarray(pred, float)
    t = np.asarray(true, float)
    ok = np.isfinite(p) & np.isfinite(t)
    p, t = p[ok], t[ok]
    out = {"label": label, "n": int(len(p))}
    if len(p) < 2:
        return out

    # Ties in the measured value carry no direction to get right, so sign
    # accuracy is computed on the triples that actually pose the question.
    nz = np.abs(t) > 1e-9
    sp, st = p[nz], t[nz]
    agree = np.sign(sp) == np.sign(st)
    # A predicted exact zero agrees with nothing; count it rather than
    # letting it quietly depress the rate without explanation.
    n_zero_pred = int((np.abs(sp) <= 1e-12).sum())
    maj = max((st > 0).mean(), (st < 0).mean()) if len(st) else float("nan")

    out.update({
        "n_directional": int(nz.sum()),
        "pearson": _pearson(p, t),
        "spearman": _spearman(p, t),
        "sign_acc": float(agree.mean()) if len(sp) else float("nan"),
        "sign_chance": float(maj),
        "n_zero_pred": n_zero_pred,
        "mae": float(np.abs(p - t).mean()),
        "rmse": float(math.sqrt(float(((p - t) ** 2).mean()))),
        "pred_sd": float(p.std()),
        "true_sd": float(t.std()),
    })
    return out


# --------------------------------------------------------------------------
# Model evaluation
# --------------------------------------------------------------------------


def _parse_idx(v):
    """diff_atoms columns are written as '[18]' by design.py."""
    if isinstance(v, (list, tuple)):
        return [int(i) for i in v]
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return []
    s = str(v).strip()
    if not s or s in ("[]", "nan"):
        return []
    return [int(i) for i in ast.literal_eval(s)]


def load_model(run_dir, device):
    """Rebuild a trained model from its run directory.

    The config is read from the run itself, not from configs/, so a sweep
    setting such as H_DIM 256 is picked up instead of silently rebuilding
    the shipped width and failing to load the state dict.
    """
    cfg_path = None
    for name in ("config_used.json", "config.yaml", "cfg.yaml", "config.json"):
        p = os.path.join(run_dir, name)
        if os.path.exists(p):
            cfg_path = p
            break
    if cfg_path is None:
        raise SystemExit(
            f"{run_dir}: no config_used.json beside the checkpoint. It is "
            "written at the end of training, so an interrupted run has "
            "none and the width it used cannot be recovered from the "
            "directory name.")
    if cfg_path.endswith(".json"):
        with open(cfg_path) as f:
            cfg = json.load(f)
    else:
        cfg = load_cfg(cfg_path)

    ckpt = os.path.join(run_dir, "best.pt")
    if not os.path.exists(ckpt):
        raise SystemExit(f"{run_dir}: no best.pt")
    state = torch.load(ckpt, map_location=device)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]

    model = IBDTA(cfg).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, cfg


@torch.no_grad()
def attributions(model, items, device, batch_size=8):
    """Atom marginals and predictions for a list of (smiles, protein).

    Returns dict keyed by (smiles, protein) -> (phi, y_hat) where phi is a
    1-D array over that molecule's own atom indices.

    Batching trims to the batch maximum exactly as encoders.collate does,
    which preserves atom indices because trimming only drops the padded
    tail. Each item's phi is then cut to its own true atom count, so an
    index from the MCS addresses the atom it came from.
    """
    out = {}
    graphs = {}
    for smi, prot in items:
        if smi not in graphs:
            graphs[smi] = smiles_to_graph(smi, MAX_ATOMS)
    todo = [(s, p) for (s, p) in items if graphs.get(s) is not None]
    n_bad = len(items) - len(todo)
    if n_bad:
        print(f"  {n_bad} items dropped: unparseable SMILES", flush=True)

    for b0 in range(0, len(todo), batch_size):
        chunk = todo[b0:b0 + batch_size]
        feats, adjs, masks, toks, plens, natoms = [], [], [], [], [], []
        for smi, prot in chunk:
            f, a, n = graphs[smi]
            m = np.zeros(MAX_ATOMS, dtype=bool)
            m[:n] = True
            tok, plen = protein_to_ints(prot, MAX_PROTEIN_LEN)
            feats.append(torch.from_numpy(f))
            adjs.append(torch.from_numpy(a))
            masks.append(torch.from_numpy(m))
            toks.append(torch.from_numpy(tok))
            plens.append(int(plen))
            natoms.append(int(n))

        n_max = max(max(natoms), 1)
        p_max = max(max(plens), 32)
        fb = torch.stack(feats)[:, :n_max].to(device)
        ab = torch.stack(adjs)[:, :n_max, :n_max].to(device)
        mb = torch.stack(masks)[:, :n_max].to(device)
        tb = torch.stack(toks)[:, :p_max].to(device)
        lb = torch.tensor(plens).to(device)

        y, contrib, alpha = model(fb, ab, mb, tb, lb)
        if contrib.dim() == 3:
            contrib = contrib.unsqueeze(1)
        if alpha.dim() == 3:
            alpha = alpha.unsqueeze(1)
        phi = contrib.sum(dim=(1, 3)).float().cpu().numpy()   # (B, n_max)
        # How many selected contacts each atom owns. An atom with none
        # has phi exactly 0 not because it is unimportant but because the
        # bottleneck never looked at it, and the two must not be confused.
        nsel = (alpha > 0).sum(dim=(1, 3)).cpu().numpy()      # (B, n_max)
        yv = y.reshape(-1).float().cpu().numpy()

        for k, (smi, prot) in enumerate(chunk):
            n = natoms[k]
            out[(smi, prot)] = (phi[k, :n].copy(), float(yv[k]),
                                nsel[k, :n].copy())
    return out


@torch.no_grad()
def verify_alignment(model, items, device, n_check=6, tol=1e-4):
    """Check that phi index i is the attribution of RDKit atom i.

    This is the failure that would corrupt the whole table while looking
    plausible. smiles_to_graph builds nodes by enumerate(mol.GetAtoms())
    and design.py takes its MCS indices from Chem.MolFromSmiles on the
    same string, so the orderings should agree, but a silent mismatch
    would pair each substituent with another atom's attribution and the
    correlations would simply come out low.

    Prop. 8 gives a direct test: removing every contact of atom i must
    move the prediction by exactly phi_i. If the index means what we
    think, the residual is at float precision. If it does not, the
    residual is the size of a contribution.
    """
    worst = 0.0
    n_done = 0
    for smi, prot in items:
        g = smiles_to_graph(smi, MAX_ATOMS)
        if g is None:
            continue
        f, a, n = g
        m = np.zeros(MAX_ATOMS, dtype=bool)
        m[:n] = True
        tok, plen = protein_to_ints(prot, MAX_PROTEIN_LEN)
        fb = torch.from_numpy(f)[None, :n].to(device)
        ab = torch.from_numpy(a)[None, :n, :n].to(device)
        mb = torch.from_numpy(m)[None, :n].to(device)
        tb = torch.from_numpy(tok)[None, :max(int(plen), 32)].to(device)
        lb = torch.tensor([int(plen)]).to(device)

        y, contrib, _ = model(fb, ab, mb, tb, lb)
        if contrib.dim() == 3:
            contrib = contrib.unsqueeze(1)
        phi = contrib.sum(dim=(1, 3))[0]                  # (n,)

        for i in range(min(n, 3)):
            drop = torch.zeros_like(contrib, dtype=torch.bool)
            drop[:, :, i, :] = True
            y2, _, _ = model(fb, ab, mb, tb, lb, drop_pairs=drop)
            got = float(y.reshape(-1)[0] - y2.reshape(-1)[0])
            want = float(phi[i])
            worst = max(worst, abs(got - want))
        n_done += 1
        if n_done >= n_check:
            break

    print(f"  alignment check: worst |delta_y - phi_i| = {worst:.3e} "
          f"over {n_done} molecules")
    if worst > tol:
        raise SystemExit(
            f"ABORT: atom attribution does not reproduce the deletion "
            f"effect (worst {worst:.3e} > {tol:.0e}). Either the graph "
            "node order differs from the RDKit atom order, or drop_pairs "
            "is not zeroing what the marginal sums. Every number in this "
            "table would be meaningless.")
    return worst


def run_one(run_dir, mmp, device, batch_size):
    model, cfg = load_model(run_dir, device)

    need = set()
    for r in mmp.itertuples(index=False):
        need.add((r.smiles_a, r.protein))
        need.add((r.smiles_b, r.protein))
    need = sorted(need)
    print(f"  {os.path.basename(run_dir)}: {len(need):,} forward items "
          f"for {len(mmp):,} triples", flush=True)

    verify_alignment(model, need[:8], device)
    attr = attributions(model, need, device, batch_size)

    d_attr, d_model, d_true, covered, full = [], [], [], [], []
    n_diff_atoms, n_diff_in_support = 0, 0
    for r in mmp.itertuples(index=False):
        ka, kb = (r.smiles_a, r.protein), (r.smiles_b, r.protein)
        if ka not in attr or kb not in attr:
            continue
        pa, ya, sa = attr[ka]
        pb, yb, sb = attr[kb]
        ia = [i for i in _parse_idx(r.diff_atoms_a) if i < len(pa)]
        ib = [i for i in _parse_idx(r.diff_atoms_b) if i < len(pb)]
        # A triple whose differing atoms all fall outside the encoded
        # molecule carries no attribution to test, so it is skipped rather
        # than scored as a predicted zero.
        if not ia and not ib:
            continue
        hits = int(sum(1 for i in ia if sa[i] > 0)
                   + sum(1 for i in ib if sb[i] > 0))
        n_diff_atoms += len(ia) + len(ib)
        n_diff_in_support += hits
        covered.append(hits > 0)
        full.append(hits == len(ia) + len(ib))
        d_attr.append(float(pa[ia].sum()) - float(pb[ib].sum()))
        d_model.append(ya - yb)
        d_true.append(float(r.delta))

    cov = np.asarray(covered, bool)
    fullcov = np.asarray(full, bool)
    da = np.asarray(d_attr, float)
    dm = np.asarray(d_model, float)
    dt = np.asarray(d_true, float)

    return {
        "run": run_dir,
        "support_coverage": {
            "n_triples": int(len(cov)),
            "triples_with_an_edited_atom_in_support": int(cov.sum()),
            "frac_triples_covered": float(cov.mean()) if len(cov) else 0.0,
            "n_edited_atoms": int(n_diff_atoms),
            "n_edited_atoms_in_support": int(n_diff_in_support),
            "frac_edited_atoms_in_support":
                float(n_diff_in_support / n_diff_atoms) if n_diff_atoms else 0.0,
        },
        "attr_vs_true": score(da, dt, "delta_attr vs delta_true"),
        "model_vs_true": score(dm, dt, "delta_model vs delta_true"),
        "attr_vs_model": score(da, dm, "delta_attr vs delta_model"),
        # Conditioned on the support actually containing the edit. If the
        # unconditional rows are flat only because the bottleneck never
        # selected the substituent, these are the rows that say whether
        # the attribution is wrong or merely silent.
        "attr_vs_true_covered": score(da[cov], dt[cov],
                                      "delta_attr vs delta_true, support covers the edit"),
        "attr_vs_model_covered": score(da[cov], dm[cov],
                                       "delta_attr vs delta_model, support covers the edit"),
        # "covers the edit" above means at least one edited atom is
        # selected, so delta_attr is still a partial sum. This row is the
        # strict version: every edited atom selected, so the predicted
        # swap is complete and the comparison is clean. Expect a small n.
        "attr_vs_true_full": score(da[fullcov], dt[fullcov],
                                   "delta_attr vs delta_true, EVERY edited atom selected"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mmp", required=True,
                    help="MMP triples csv from design.py")
    ap.add_argument("--runs", nargs="*", default=[],
                    help="run directories, each holding best.pt")
    ap.add_argument("--runs-glob", default=None,
                    help="glob for run directories, e.g. 'runs/kiba/*fold*additive'")
    ap.add_argument("--out", default="results/counterfactual.json")
    ap.add_argument("--result-root", default="./result",
                    help="where training runs were written (OUTPUT_DIR)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-triples", type=int, default=None,
                    help="cap for a smoke test; omit for the full set")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    runs = list(args.runs)
    if args.runs_glob:
        runs += sorted(d for d in glob.glob(args.runs_glob) if os.path.isdir(d))
    runs = [r for r in dict.fromkeys(runs) if os.path.isdir(r)]

    # Arm tags are set per experiment, so the directory name is not
    # guessable from the dataset: the KIBA additive arm is tagged h256,
    # not "additive". Rather than fail with a glob that matched nothing,
    # find the trained runs and say what is there.
    if not runs:
        found = sorted(
            os.path.dirname(p)
            for p in glob.glob(os.path.join(args.result_root, "**", "best.pt"),
                               recursive=True))
        if not found:
            raise SystemExit(
                f"no run directories with a best.pt under "
                f"{args.result_root}. Pass --result-root if the runs live "
                "elsewhere.")
        print(f"no run matched. Trained runs under {args.result_root}:\n")
        for d in found:
            done = os.path.exists(os.path.join(d, "test_metrics.json"))
            cfgd = os.path.exists(os.path.join(d, "config_used.json"))
            flag = "" if (done and cfgd) else "   [incomplete: " + ", ".join(
                x for x, ok in (("no test_metrics", done),
                                ("no config_used", cfgd)) if not ok) + "]"
            print(f"  {d}{flag}")
        print("\nRerun with the ones you want, e.g.\n"
              f"  python run_counterfactual.py --mmp {args.mmp} "
              f"--runs {' '.join(found[:5])}")
        raise SystemExit(0)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    mmp = pd.read_csv(args.mmp)
    if args.max_triples:
        mmp = mmp.head(args.max_triples)
    print(f"{len(mmp):,} triples, {len(runs)} run(s), device={device}")

    results = []
    for r in runs:
        try:
            results.append(run_one(r, mmp, device, args.batch_size))
        except SystemExit as e:
            print(f"  skipping {r}: {e}", file=sys.stderr)

    if not results:
        raise SystemExit("no run produced a result")

    # ---- report ----------------------------------------------------------
    keys = ("attr_vs_true", "model_vs_true", "attr_vs_model",
            "attr_vs_true_covered", "attr_vs_model_covered",
            "attr_vs_true_full")

    print(f"\n{'=' * 74}\n  Does the support contain the atoms being edited?"
          f"\n{'=' * 74}")
    print(f"  {'':8}{'triples cov.':>14}{'edited atoms cov.':>20}")
    for r in results:
        c = r.get("support_coverage")
        if not c:
            continue
        print(f"  {os.path.basename(r['run'])[:8]:8}"
              f"{c['frac_triples_covered']:>13.1%}"
              f"{c['frac_edited_atoms_in_support']:>19.1%}")
    print("\n  An edited atom outside the support has phi exactly 0, so the"
          "\n  predicted swap is 0 and matches no sign. That is the"
          "\n  attribution being SILENT about the edit, which is a different"
          "\n  failure from being wrong about it, and the two rows below"
          "\n  separate them.")
    print(f"\n{'=' * 74}\n  Counterfactual evaluation, {len(results)} run(s)\n{'=' * 74}")
    for k in keys:
        rows = [r[k] for r in results if r[k].get("n", 0) >= 2]
        if not rows:
            continue
        # n differs per fold for the conditioned rows, since coverage
        # does, so it belongs in the table and not in the header.
        print(f"\n{rows[0]['label']}")
        print(f"  {'':8}{'n':>7}{'dir':>7}{'Pearson':>9}{'Spearman':>9}"
              f"{'sign':>8}{'chance':>8}{'MAE':>8}{'pred==0':>9}")
        for r, res in zip(results, rows):
            z = res.get("n_zero_pred", 0)
            nd = max(res.get("n_directional", 1), 1)
            print(f"  {os.path.basename(r['run'])[:8]:8}"
                  f"{res['n']:>7,}{res.get('n_directional', 0):>7,}"
                  f"{res['pearson']:>9.3f}{res['spearman']:>9.3f}"
                  f"{res['sign_acc']:>8.3f}{res['sign_chance']:>8.3f}"
                  f"{res['mae']:>8.3f}{z / nd:>8.1%}")
        if len(rows) > 1:
            for name in ("pearson", "spearman", "sign_acc", "mae"):
                v = [x[name] for x in rows if np.isfinite(x[name])]
                if len(v) > 1:
                    print(f"  {name:<12} {np.mean(v):+.4f} +/- "
                          f"{np.std(v, ddof=1):.4f}  over {len(v)} runs")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
