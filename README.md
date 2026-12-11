# IB-DTA — Interaction Bottlenecks for Drug–Target Prediction

Making the interaction map the **only** path to the prediction, so that an
explanation is the mechanism rather than a description of it.

---

## Status

**Davis and KIBA are both complete**, including both baseline arms on
each. 94 training runs: four split regimes, a seven-point budget sweep at
three seeds, a ten-configuration hyperparameter sweep selected on
validation only, the five canonical folds of each dataset for the
additive decode, the pooled decode and a retrained DeepDTA, and a
three-seed replication of one fold. The accuracy cost of exact
attribution is a measurement rather than a bound, and it is now
decomposed into a decode cost and an encoder deficit.

**The binding-site analysis is done** and produced the paper's sharpest
result: the pooled map scores *better* on pocket overlap than ours while
being 0.92 Jaccard-identical across different ligands, so the field's
standard biological validation is passed by maps that are barely a
function of the drug.

**The counterfactual evaluation is done**, and it is the third negative
result: the exact attribution does not predict the effect of a
substituent swap, at sign accuracy 0.114 against 0.523 chance and 0.541
where the support contains the edited atoms, while the model's own
predictions of the same quantity reach 0.675. Exactness is necessary but
not sufficient for actionability.

**KIBA cold-start is done**, both regimes and both arms, and it killed a
prediction of ours: the bottleneck does *not* act as a regulariser on
unseen chemistry. It also turned up the one accuracy-adjacent advantage
of the additive decode we have measured, a bounded output range.

**Running now:** the dense-softmax additive arm
(`run_dense_additive.py`), which is the control for the counterfactual
result. It keeps the additive decode, so exactness and Shapley
equivalence hold identically, and removes sparsity, so every atom carries
non-zero attribution and the "your support never looked at the
substituent" objection cannot be made. If it also fails the
counterfactual test the claim is about exact attribution in general; if
it passes, the claim narrows to sparse bottlenecks.

**Still open:** MGraphDTA and NHGNN-DTA are quoted rather than retrained,
so the Davis gap to the top of the table is an upper bound across
protocols rather than a difference on shared rows. Replacing the ligand
encoder is the experiment that would change the paper's accuracy
standing.

Every number in this file is measured at full scale. Nothing here is a
demonstration run.

### What this establishes

Three claims, in the order the evidence supports them.

1. **A pooled attention map cannot be read as an explanation.** Not
   "is often misleading": cannot. We construct, by direct optimisation, an
   attention map at total-variation distance 0.857 from a trained model's
   own map that reproduces its predictions to 1.3e-04. The displayed
   heatmap is one of many consistent with the same output.
2. **Replacing the contraction with an additive decode makes attribution
   exact.** Deleting any subset of contacts moves the prediction by the
   sum of their contributions, verified to 1.5e-08. Attributed importance
   and causal effect become the same number by construction rather than
   by correlation.
3. **The sparsity is free.** No budget from k=2 to k=64 is
   distinguishable from a dense model retaining all 21,012 contacts, which
   bounds the cost of a ten-thousandfold reduction in the interaction map
   below about 0.05 MSE.
4. **Neither standard validation practice detects the difference.** The
   deletion test scores the two architectures equally (+0.759 against
   +0.758), and the pooled map scores *higher* on binding-pocket overlap
   while being 0.92 Jaccard-identical across ligands. Agreement with
   known biology is achieved by ceasing to be a function of the pair.
5. **Exactness is not sufficient for design.** Measured against 4,986
   matched-pair affinity differences, the exact attribution does not
   predict a substituent swap, even where the support contains the
   edited atoms. This one cuts against the method proposed here.

What it costs is accuracy against tuned pooled models, measured and
reported below rather than in a footnote. The two are separable questions
and this file keeps them separate.

### Sparsity has no measurable accuracy cost

Cold-target, top-k against the dense control, three seeds per budget:

| k | support | MSE | vs dense |
|---|---|---|---|
| 2 | 2 | 0.5081 ± 0.0236 | +0.032 |
| 4 | 4 | 0.4924 ± 0.0277 | +0.017 |
| 8 | 8 | 0.4905 ± 0.0633 | +0.015 |
| 16 | 16 | 0.4891 ± 0.0299 | +0.013 |
| **32** | 32 | **0.4663 ± 0.0187** | −0.010 |
| 64 | 64 | 0.4725 ± 0.0329 | −0.003 |
| dense | **21,012** | 0.4759 ± 0.0341 | — |

All seven points now have three seeds.

**No budget differs significantly from dense, k=2 included: two contacts
against twenty-one thousand.** Dense ranks 3rd of 7, and two budgets beat
it numerically.

Read this as a bound rather than as a flat curve. The ordering of the
means does run monotonically with k, and a Spearman test on those six
means returns ρ = −0.943, p = 0.005. That test is the wrong one: it treats
each mean as a single observation and discards the sd ≈ 0.036 each one
carries. Regressing the 18 individual runs on log₂k gives a slope of
−0.0074 per doubling with p = 0.110 and a confidence interval spanning
zero. The total effect across a 32-fold range of k is 0.037 MSE against a
within-budget sd of 0.036, so three seeds cannot resolve it either way.

The claim the data supports: **any accuracy cost of reducing the support
from 21,012 contacts to 2 is below about 0.05 MSE.** Resolving whether the
true effect is zero or merely small would need roughly 15 seeds per
budget, about 90 runs, for a result that would still read "small".

Earlier revisions of this file described a knee at k=8. That came from
single-seed data: k=8 measured 0.5621 at one seed and 0.4416 at another, a
swing larger than the entire range across budgets. The knee was noise and
the description is withdrawn.

### Attribution

Across all 40 Davis runs: `exact_ok` true, worst
relative residual `1.8e-07`,
AFS between `+0.683` and `+0.792`.

**Polarity separates sparse from dense with no overlap.**

| selection | runs | polarity |
|---|---|---|
| entmax / top-k | 37 | exactly `1.0`, every run |
| dense softmax | 3 | all below `1.0` |

Polarity is `(AUC_most - AUC_least) / max(...)`, so it reaches exactly 1
only when deleting the *least* important contacts moves the prediction by
precisely zero. That requires those contacts to contribute exactly zero,
which is what α-entmax and top-k give and softmax structurally cannot.
The deletion audit detects the exact-zero property directly, rather than
inferring it from small weights.

Five top-k runs report a relative residual of exactly `0.0`. Those are the
k=2 and k=4 runs, where deleting the top five contacts deletes the whole
support.

Note that the dense control is softmax selection with the **additive**
decoder, so it satisfies exactness too. Exactness is a property of the
decoder, not of the selection. The genuinely pooled comparator needed to
show a pooled decoder violates it is `pooled_decoder.py`, run over the
same folds: its attributed magnitude is off by 4.79 pKd, a relative error
of 0.81.

### Split regimes

Davis, full scale, default configuration (adaptive entmax):

| Split | MSE | CI | r² | seeds |
|---|---|---|---|---|
| random | 0.3395 ± 0.0223 | 0.8464 ± 0.0102 | +0.57 | 3 |
| **cold-target** | **0.4846 ± 0.0429** | **0.7640 ± 0.0144** | +0.26 | 5 |
| cold-drug | 0.7563 ± 0.1652 | 0.6435 ± 0.0417 | −0.16 | 5 |
| scaffold | 1.1399 | 0.5973 | −0.75 | 1 |

### What it costs on accuracy

Canonical DeepDTA fold protocol, five folds, Davis. Rows marked
**measured here** were trained by us on the same partitions; the rest are
quoted from the cited works and are not directly comparable to each other.

| Model | MSE | CI | measured here |
|---|---|---|---|
| NHGNN-DTA* | 0.196 | 0.914 | |
| MGraphDTA | 0.207 | 0.900 | |
| GraphDTA (GIN) | 0.229 | 0.893 | |
| **pooled decode, our encoders** | **0.253 ± 0.006** | 0.880 ± 0.004 | yes |
| **DeepDTA, retrained** | **0.253 ± 0.007** | 0.884 ± 0.005 | yes |
| pooled decode, h=256 | 0.257 ± 0.011 | 0.882 ± 0.005 | yes |
| DeepDTA (published) | 0.261 | 0.878 | |
| **IB-DTA** (tuned, h=256) | **0.331 ± 0.035** | 0.850 ± 0.013 | yes |
| IB-DTA (shipped config) | 0.362 ± 0.012 | 0.840 ± 0.005 | yes |

<sub>* different split protocol, included because omitting the strongest
reported result would flatter ours.</sub>

IB-DTA is behind, and we state it plainly because the alternative is for a
reader to discover it.

**The gap is not the sparsity.** The dense control uses the same
architecture with no bottleneck, all 21,012 contacts retained, and scores
0.4759 on cold-target against 0.4663 at k=32. Removing the bottleneck
recovers nothing.

**The gap is not the encoders either.** This is the result that took the
longest to get and it is the one that matters. Swapping only the decoder,
on the *same* encoder objects, loader, folds, optimiser, schedule and
stopping rule, the pooled arm reaches 0.253 and a retrained DeepDTA
reaches 0.253. These encoders with a conventional decoder are worth what
a published convolutional architecture is worth.

**So the additive decode carries the whole difference**, and it is now a
measurement rather than a bound:

| paired comparison, 5 folds | Δ MSE | 95% CI | folds |
|---|---|---|---|
| additive − pooled (h=128) | **+0.0775** | [+0.036, +0.119] | 5/5 |
| additive − DeepDTA retrained | +0.0783 | [+0.032, +0.125] | 5/5 |
| pooled − DeepDTA retrained | +0.0008 | [−0.013, +0.014] | n.s. |
| shipped − tuned (h=256) | +0.0310 | [−0.009, +0.071] | 4/5 |

Two independent routes give +0.078 to three decimals. The 0.124 against
MGraphDTA stays an upper bound, since that architecture has not been
retrained here.

Our retrained DeepDTA reaching 0.253 against the authors' reported 0.261
is what licenses reading the quoted rows as comparable at all.

### What +0.078 MSE buys

Same two arms, same five folds, same deletion audit.

| | pooled bilinear | additive (ours) |
|---|---|---|
| test MSE | **0.253** | 0.331 |
| AFS, mean | +0.714 | +0.746 |
| AFS, range across folds | 0.216 | **0.057** |
| contacts ranked | 23,622 | **40.6** |
| magnitudes | none | **exact to 1e-7** |
| map identifiable | no | **yes** |

**A result we did not expect, reported because it narrows our own claim.**
AFS is +0.714 for the pooled map against +0.746 for ours. On average the
two rank contacts comparably, so the familiar line that bilinear attention
maps are uninformative is *not* supported by this measurement. What
separates them is that the pooled score is four times less stable across
folds, it spreads over 582× more contacts, and it carries no magnitudes:
an attention weight is not in pKd units, so no quantity on that map
predicts what deletion does.

We report no exactness residual for the pooled arm. A deletion bound can
only be violated by a quantity that claims to satisfy it, and quoting one
would dress a definition as a measurement.

Two costs of the method that this does not excuse. On Davis IB-DTA is
four times less stable across folds than the pooled arm (range 0.0866
against 0.0169), **though KIBA reverses this**: 0.0166 against 0.5699,
with a 1413× variance ratio under reseeding on one fold. The instability
is a small-data effect rather than a property of the bottleneck, and both
directions are reported below. And it is roughly ten times slower per
epoch, since the decoder scores every selected contact where the
contraction evaluates one head once.

### KIBA, five folds

Same two arms on KIBA's canonical folds, interleaved by fold, plus a
retrained DeepDTA on the same partitions.

| | additive h=256 | pooled h=128 | DeepDTA retrained |
|---|---|---|---|
| MSE, 5-fold mean | **0.2308 ± 0.0068** | 0.3301 ± 0.2384 | 0.1793 ± 0.0049 |
| published reference | | | 0.194 |

| paired comparison, 5 folds | Δ MSE |
|---|---|
| additive − pooled (decode cost) | **+0.0066** |
| pooled − DeepDTA retrained (encoder deficit) | **+0.0449** |

**KIBA decomposes the opposite way to Davis, and that is the useful
result.** On Davis the decode carries the whole difference (+0.0775) and
the encoders are worth exactly what a published convolutional
architecture is worth (+0.0008, n.s.). On KIBA the decode costs almost
nothing (+0.0066) and the deficit moves to the encoders (+0.0449). KIBA
has 2,068 distinct ligands against Davis's 68, so it stresses the drug
encoder thirty times harder, and a three-layer graph convolution over
those scaffolds loses to a character CNN over SMILES.

So the cost of the mechanism this repo proposes **falls twelvefold on the
larger dataset**, while what remains is a component that is not the
contribution. Replacing the ligand encoder is the highest-value
outstanding experiment for that reason.

The pooled mean carries a ±0.2384 spread because of one fold.

### One fold, three seeds

The KIBA pooled arm returned 0.7537 MSE on fold 4 against 0.184 to 0.252
elsewhere, at its **best** concordance index of the five (0.850). Ranking
intact and calibration destroyed is what a damaged checkpoint looks like,
so it was checked against the validation score it was selected on before
being accepted. It reproduces, at 0.2034. The collapse is between
validation and test: the training log shows validation spiking from 0.234
to 0.676 between epochs 50 and 60, so the best-validation checkpoint sits
on a knife edge.

Both arms were then rerun on that fold at three seeds, identical data and
protocol, only the initialisation differing:

| seed | additive | pooled |
|---|---|---|
| 2048 | 0.2419 | 0.7537 |
| 7 | 0.2366 | 0.3260 |
| 13 | 0.2275 | 0.2438 |
| sd | **0.0073** | 0.2738 |
| range | **0.0144** | 0.5099 |

Variance ratio **1413×**, F(2,2) = 1413 against a 95% critical value of
39.0. The pooled decoder's test error moves by a factor of 3.1 with the
seed alone; ours by 1.06.

**This reverses the Davis finding and the reversal is the point.** Across
folds, Davis spans 0.0866 MSE for the additive arm against 0.0169 for the
pooled one; KIBA spans 0.0166 additive against 0.5699 pooled. So the
bottleneck is the more stable arm once the data is large enough, and the
less stable arm when it is not. Earlier revisions of this file said
IB-DTA is "five times less stable" full stop. That was true of Davis and
false of KIBA, and the claim is now stated per dataset.

**It does not extend to unseen chemistry.** We predicted the bottleneck
would act as a regulariser and pay off most where the chemistry is held
out. It does not. On KIBA cold-drug:

| regime | decode | MSE | trim 1% | median \|e\| | CI | predicted range | out |
|---|---|---|---|---|---|---|---|
| cold-drug | additive | 0.618 | 0.473 | 0.294 | 0.738 | [9.28, 17.68] | 1 |
| cold-drug | pooled | **0.531** | **0.392** | **0.263** | **0.758** | [−1.07, 20.94] | 2 |
| scaffold | additive | **0.651** | 0.539 | 0.336 | 0.681 | [9.31, 14.98] | **0** |
| scaffold | pooled | 2856 | **0.538** | **0.287** | **0.698** | [−36.2, 2241] | 91 |

<sub>Labels span [0.00, 16.40] on cold-drug and [8.10, 17.20] on
scaffold. "trim 1%" discards the worst 1% of squared errors; "out" counts
predictions outside the label range. Benchmark means for reference:
additive 0.2308, pooled 0.3301.</sub>

**On cold-drug the pooled decoder simply wins**, on every column
including trimmed MSE, so its advantage is real and not an artefact of a
few outliers. We predicted the bottleneck would act as a regulariser and
pay off most where chemistry is held out. It does not. The bottleneck
helps under reseeding on a large dataset and hurts under distribution
shift, and both directions are reported.

**On scaffold the 2856 is not a broken model.** CI 0.698 is slightly
better than ours, median error 0.287 beats our 0.336, and the two are
indistinguishable at 0.538 vs 0.539 once the worst 1% of squared errors
is dropped. About 100 predictions, 0.42% of the split, hold essentially
all of it, the worst off by 2228 pKd.

**What differs is the size of the excursion, not its presence.** The
additive arm leaves the label range once in 47,302 predictions across
both regimes, by 1.28 pKd, with predicted ranges spanning 5.7 and 8.4
pKd. The pooled arm leaves it 93 times, by up to 2224 pKd, spanning 22
and 2277. That follows from the decode: `y = bias + Σ α·g(h_i,h_j)` with
α on the simplex, so the output is a convex combination of per-contact
scores and lies in their hull whatever the support holds — enlarging the
support cannot inflate it. The bound is the range of `g`, which is
learned and need not match the labels, so small excursions stay possible;
leaving the scale does not. The pooled decoder puts its MLP *after*
pooling, where nothing bounds it.

The additive support widens from 78.9 contacts to 104.7 and then 140.9 as
the shift grows, consistent with the mechanism spreading its mass when
the chemistry is unfamiliar. Exactness and faithfulness are unaffected by
any of it: AFS +0.7544 and residual 1.4e-06 under scaffold shift, the
same as in distribution.

### Does the model look at the binding site?

Every faithfulness result above is internal: exactness says the
attribution describes the model, not that the contacts are the ones a
crystallographer would pick. Both benchmarks are kinase panels, so the
ATP pocket is locatable from sequence by the catalytic motifs of the ePK
fold. Requiring HRD and DFG at their characteristic 10–45 residue
spacing, with the G-loop and VAIK lysine extending the pocket when found,
resolves a catalytic domain in 299 of 379 Davis sequences (78.9%) and 177
of 229 KIBA sequences (77.3%).

Two measurement limits first. The protein CNN crops 15 positions, so
output index *j* is a function of residues *j*…*j+15*: attribution is at
**16-residue resolution**, not per residue, and that is the encoder's
limit rather than the bottleneck's. And a pocket covering 21% of residues
covers 44% of such windows, capping enrichment at 2.3–5.7× by protein.
The pooled arm is scored on its top-N weights with N the additive model's
support on the same complex, since a sparse selection and a dense
distribution are not comparable.

| | Davis additive | Davis pooled | KIBA additive | KIBA pooled |
|---|---|---|---|---|
| enrichment, window touches pocket | 1.57 | **1.92** | 0.96 | **1.44** |
| enrichment, window centre in pocket | 1.13 | **2.13** | 0.89 | — |
| ceiling | 5.70 | 5.70 | 5.07 | 5.07 |
| Jaccard, same target, different ligand | **0.35 ± .082** | 0.92 ± .034 | **0.52 ± .017** | 0.90 ± .073 |
| size-matched null | 0.012 | 0.036 | 0.025 | 0.038 |
| excess over null | **+0.339** | +0.885 | **+0.497** | +0.858 |
| Jaccard, different targets | 0.010 | 0.030 | 0.019 | 0.029 |

<sub>Jaccard rows are means ± s.d. over all five folds of each dataset on
the whole test split, pooled at N=40. The null is the overlap two
size-matched random selections from the same protein would show, so the
excess is the part not explained by one arm selecting more windows. The
contrast is flat across budgets: pooled excess runs +0.880, +0.884,
+0.885 at N = 10, 20, 40 on Davis and +0.841, +0.855, +0.858 on KIBA.</sub>

<sub>Random-order selection returns 1.00× in every cell, which is the
check that the chance level is computed correctly.</sub>

**The pooled map finds the pocket better than ours does.** We report it
because it is the result a reader would most want hidden, and because the
explanation is the more interesting finding.

**It achieves that by ignoring the ligand.** Over five folds of each
dataset its top-N windows are 0.92 ± .034 (Davis) and 0.90 ± .073 (KIBA)
Jaccard-identical for two different compounds against one target, against
0.35 ± .082 and 0.52 ± .017 for ours. Jaccard rises with set size, so the
excess over a size-matched random null is the honest figure: +0.885 and
+0.858 pooled against +0.339 and +0.497 additive, flat from N=10 to
N=40. Both arms are target-specific at 0.007–0.029 across targets, and
neither is positionally collapsed. So the pooled attention map is close
to a static, protein-only pocket prior. It scores well on the field's
standard validation precisely because it has largely stopped being a
function of the pair, and a map that barely moves when the drug changes
cannot explain a specific drug–target prediction, whatever it overlaps.

This is the empirical counterpart to the non-identifiability
construction. That says a pooled map cannot be read as an explanation;
this says what such a map does instead, and that the accepted way of
validating one rewards exactly that degeneration.

What we do not claim: that our selected contacts are the crystallographic
contacts. A motif-derived pocket is a prior, coverage is 77–79%, and the
resolution is a window. The paired comparison between decoders does not
depend on which subset is resolvable, since both are scored on identical
sequences, and that is the comparison we rest on.

### Counterfactual evaluation: the attribution does not survive it

The matched-molecular-pair test asks something no theorem here
guarantees: whether the attribution tracks *physical reality* rather than
the model's own arithmetic. Two compounds share a scaffold and differ in
one substituent, both measured against the same target, and the model
predicts the measured affinity change from attribution alone by summing
the atom marginals of the differing atoms.

This sat unrun because the design said MMP triples had to be held out of
training, which meant five new KIBA runs. **It does not need them.**
Restricting triples to pairs whose *both* measurements fall in the
canonical independent test split means every existing fold checkpoint has
already never seen them.

| | |
|---|---|
| triples | 4,986 |
| compound pairs / targets | 2,377 / 192 |
| carrying a direction (Δ ≠ 0) | 2,789 |
| mean \|Δ\| on those | 0.717 |
| sign balance | 52.3 / 47.7, so chance = 0.523 |

```bash
python run_counterfactual.py --mmp results/mmp_kiba_test.csv \
    --runs-glob "result/kiba/benchmark/fold*_h256"
```

Five fold checkpoints, mean ± sd:

| | Pearson | sign acc. | Δ̂ = 0 |
|---|---|---|---|
| Δ_model vs Δ_true | **+0.570 ± .015** | **0.675 ± .015** | 0% |
| Δ̂ vs Δ_true | −0.007 ± .049 | 0.114 ± .070 | 78.4% |
| Δ̂ vs Δ_model | −0.010 ± .049 | 0.100 ± .058 | 78.4% |
| *support covers the edit* | | | |
| Δ̂ vs Δ_true | +0.012 ± .097 | 0.541 ± .037 | 0% |
| Δ̂ vs Δ_model | +0.007 ± .090 | 0.514 ± .046 | 0% |

**The model predicts the swap; its attribution does not.** Δ_model reaches
sign accuracy 0.675 against 0.523 chance with a spread of 0.015, so a
substituent's effect is represented somewhere in the network. The exact
attribution reaches 0.114.

**Most of that is silence rather than error.** An edited atom outside the
support has φ exactly 0, so Δ̂ is zero and matches no sign, which drags
sign accuracy below chance while leaving the correlation at zero. The
support contains 5.5% of edited atoms (1.1% to 12.6% by fold) and at
least one edited atom in 20.1% of triples.

**Conditioning on coverage does not rescue it**, which is the control for
the obvious objection. Where the support does contain the edit, sign
accuracy is 0.541 ± 0.037 against a 0.525 chance level on those subsets,
paired t₄ = 1.04. Requiring *every* edited atom to be selected does not
change it. Nor does Δ̂ track the model's own response there (0.514 against
0.519), so the network's reaction to a swap is carried by the encoders
redistributing contributions over the atoms that did **not** change.

**What this costs and what it does not.** Exactness, Shapley equivalence,
identifiability and the ligand-invariance result are untouched; they are
verified identities or separate measurements. What it withdraws is the
inference from them to design. An attribution can be exact, complete and
Shapley-equal and still fail to predict the consequence of an edit,
because the deletion bound holds embeddings fixed and a swap recomputes
them. **Exactness is necessary but not sufficient for actionability**, as
the deletion audit found ranking necessary but not sufficient for
exactness.

An alignment check runs before any scoring, since a mismatch between MCS
atom indices and graph node order would pair each substituent with
another atom's attribution and simply return low correlations, which
reads as a result. Removing every contact of atom *i* must move the
prediction by exactly φ_i; measured at 1e-06 or better on all five folds,
and the run aborts above 1e-04.

**The control still to run.** The dense-softmax additive variant
satisfies exactness with no sparsity, so its support covers every atom.
If it also fails this test the claim is general; if it passes, the claim
narrows to sparse bottlenecks specifically. That arm is the highest-value
outstanding experiment.

### What tuning recovers, and where it stops

Single-factor variants on fold 0, selected on validation MSE only, epoch
ceiling 250, patience 50. The test set was never read during the sweep.

| configuration | val MSE | val CI | support | best epoch |
|---|---|---|---|---|
| shipped (h=128, lr 5e-4) | 0.3334 | 0.841 | 107.0 | 74 |
| **lr = 1e-3** | **0.2798** | 0.859 | 32.7 | 155 |
| h = 256 | 0.2894 | 0.856 | 22.0 | 69 |
| h = 512 | 0.2896 | 0.859 | 23.3 | 116 |
| h = 384 | 0.2943 | 0.856 | 24.1 | 102 |
| protein crop = 800 | 0.2964 | 0.854 | 39.8 | 152 |
| λ_sparse = 1e-4 | 0.3214 | 0.853 | 53.8 | 74 |
| λ_rank = 0.8 | 0.3287 | 0.860 | 48.3 | 43 |
| λ_rank = 0.3 | 0.3459 | 0.832 | 32.8 | 80 |
| lr = 2e-4 | 0.4019 | 0.817 | 19.9 | 63 |

<sub>λ_rank rows measured at patience 25; every other row at 50.</sub>

**Capacity saturates.** 256, 384 and 512 agree to within 0.005 against a
seed-to-seed sd of 0.043. There is nothing further up that axis, so 256 is
a choice rather than the largest width anyone reached.

**Capacity was not the lever.** The step size alone reaches 0.2798 at the
*original* 128 width with 424,579 parameters, beating every capacity
setting while using a third of the weights of the 256-wide model. The
shipped configuration was mistuned, not capacity-starved. `lr = 2e-4` is
the control that makes this credible: moving the step size the other way
costs 0.069, so the axis is real rather than an artefact of one split.

**Five unrelated changes all land between 0.280 and 0.296.** That looks
like a ceiling for this architecture on this fold rather than a lever
anyone has found, and it is the reason the accuracy gap is reported as a
bound: tuning recovers about 0.04 validation MSE, after which these knobs
stop paying.

**Accuracy and sparsity move together here.** Every configuration that
improves on the shipped one also shrinks the support, from 107 contacts to
between 22 and 40. The better model is the sparser one, across seven
independent changes.

Two caveats that matter for how these numbers should be read. Twelve
configurations have now been scored against one validation split, so the
winner's 0.2798 is optimistically biased; the top four span 0.015 against
a seed sd of 0.043 and are not separable. Seed replication
(`--confirm`) and the five-fold test result are the only honest basis for
choosing between them, and the five-fold result quoted above was measured
at `h = 256`, before the step size was known to matter.

Patience is part of the protocol rather than a convenience: the best
epochs here run from 43 to 155, so a tight patience truncates some
configurations and not others. `--patience` tags its results separately so
the two cannot be averaged together by accident.

### The tuned model keeps its attribution

Rerunning the deletion audit on all five tuned folds:

| | value |
|---|---|
| support | 40.6 ± 22.6 contacts of 21,012 |
| AFS | +0.746 ± 0.023 |
| exactness residual | 1.2e-07 worst, 2.1e-08 best |

The accuracy was not bought back from the property the architecture
exists for. Fold 1 is the outlier throughout: it stopped earliest at
epoch 48, settled on 80.1 contacts against 23.8 to 37.8 elsewhere, and
returned the worst MSE of the five at 0.389. The retrained DeepDTA rules
out fold difficulty, since fold 1 is its *second best* at 0.248, so the
problem is our optimisation and not the data. The other four lie between
0.303 and 0.339, giving 0.316 ± 0.016 without it. We report the five-fold
mean.

### Cold-drug is a negative result, not a bug

r² per seed: −0.577, −0.227, −0.069, +0.019, +0.038. At or below zero
means the model does no better than predicting the mean, and early
stopping fired as early as epoch 1. The model generalises to unseen
targets and not to unseen drugs. Davis has 68 compounds, so holding out 14
leaves 54 to learn chemistry from.

The scaffold split uses a byte-identical partition to cold-drug here, so
it is not independent evidence. The two runs landed 0.34 MSE apart, which
measures the instability of this regime rather than a difference between
regimes.

---

## Base paper

This work extends **DrugBAN**:

> **Bai, P., Miljković, F., John, B. & Lu, H.** (2023).
> *Interpretable bilinear attention network with domain adaptation improves
> drug–target prediction.*
> **Nature Machine Intelligence** 5, 126–136.
> doi:[10.1038/s42256-022-00605-1](https://doi.org/10.1038/s42256-022-00605-1)
> · [paper](https://www.nature.com/articles/s42256-022-00605-1)
> · [preprint](https://arxiv.org/abs/2208.02194)
> · [code](https://github.com/peizhenbai/DrugBAN)

DrugBAN is the right starting point for three reasons: it is the canonical
model for explicit drug–target interaction modelling, its code is public
and runnable, and it is still the comparator recent work benchmarks against
(for example [Top-DTI](https://academic.oup.com/bioinformatics/article/41/Supplement_1/i133/8199357),
*Bioinformatics* 2025).

```bibtex
@article{bai2023drugban,
  title   = {Interpretable bilinear attention network with domain adaptation
             improves drug-target prediction},
  author  = {Bai, Peizhen and Miljkovi{\'c}, Filip and John, Bino and Lu, Haiping},
  journal = {Nature Machine Intelligence},
  volume  = {5}, pages = {126--136}, year = {2023},
  doi     = {10.1038/s42256-022-00605-1}
}
```

---

## The idea in one diff

DrugBAN builds an explicit atom × residue interaction map, then collapses it
(`ban.py`, `attention_pooling`):

```python
fusion_logits = einsum('bvk,bvq,bqk->bk', v, att_map, q)   # map -> joint vector
```

After that contraction, no individual contact is on the critical path to the
output. The attention map *correlates* with the prediction; it does not
*produce* it. Every interpretable DTA model in this lineage shares that shape
and validates its explanations by visual overlap with known binding sites —
never by a causal test.

IB-DTA replaces the contraction with an additive decode over a sparse support:

```
ŷ  =  b  +  Σ(i,j)∈S  α_ij · g_θ(h_i, h_j)
```

No joint vector. Deleting a contact changes the output by **exactly** that
contact's contribution, so attributed importance and causal effect are the
same number by construction — verified numerically to 1.5 × 10⁻⁸.

Each selected pair carries a **signed contribution in pKd units**, so the
model states not just *where* it looks but *how much that contact is worth*.

---

## Quick start

```bash
pip install -r requirements.txt

python test_ib.py                                  # 8 property tests, ~30 s
python download_data.py --datasets davis           # 30,056 pairs, pKd
python splits.py --csv datasets/davis/full.csv --out datasets/davis
python train_ib.py --cfg configs/IBDTA.yaml --data davis --split cold_target
python run_experiments.py --quick                  # figures/ + results/
```

To reproduce the theory table without training anything, on CPU in about
half an hour:

```bash
python verify_theory.py            # propositions 1-9
python verify_generalization.py    # capacity vs budget and sample size
python verify_identifiability.py   # adversarial map under a pooled decoder
```

For numbers comparable with published Davis and KIBA tables, build the
canonical folds first and train against them:

```bash
python benchmark_split.py --datasets davis kiba
python train_ib.py --cfg configs/IBDTA.yaml --data davis --split benchmark/fold0
```

No `dgl` required — the default encoders are plain PyTorch. That removes the
dependency most likely to break a reproduction, and makes the Colab notebook
install in seconds.

**Colab:** `notebooks/IB_DTA_Colab.ipynb` — upload the zip, run top to bottom,
~10–15 min on a free CPU instance.

---

## What's here

| File | Purpose |
|---|---|
| `ib_layer.py` | `InteractionBottleneck`: α-entmax (vendored), sparse selection, additive pair decoder, adaptive budget, chunked decoding |
| `encoders.py` | dgl-free GCN + CNN encoders with **exact** padding masks; RDKit featurisation; dataset and collate |
| `models_ib.py` | `IBDTA` model, losses (MSE + ranking + sparsity), regression and classification metrics |
| `faithfulness.py` | Deletion-curve audit, AFS/polarity, additive-exactness check, adapters for baselines |
| `patch_ban.py` | Reversible monkey-patch so DrugBAN itself can be audited (no-op on the default path) |
| `splits.py` | random / cold-drug / cold-target / scaffold splits, leakage audit, **duplicate audit** |
| `download_data.py` | Davis, KIBA, BindingDB, BioSNAP, Human into one schema |
| `train_ib.py` | Training entry point |
| `run_experiments.py` | E0–E6 suite → `figures/`, `results/` |
| `benchmark_split.py` | Canonical DeepDTA fold protocol: 6 parts, 1 held out, 5-fold CV over the rest. Use this for numbers comparable with published tables |
| `design.py` | Matched molecular pairs via Bemis–Murcko scaffolds + MCS, atom-level attribution, counterfactual swap evaluation |
| `run_counterfactual.py` | The MMP counterfactual on existing checkpoints, with an atom-index alignment check that aborts rather than returning a plausible low correlation |
| `kinase_motifs.py` | ATP-pocket location from sequence via ePK catalytic motifs, anchored on HRD+DFG spacing |
| `validate_biology.py` | Pocket enrichment and ligand-dependence (Jaccard) for both decoders, with matched support and a positional-bias diagnostic |
| `run_kiba_final.py` | The two arms over KIBA's canonical folds, interleaved by fold so stopping leaves matched pairs |
| `run_kiba_splits.py` | KIBA cold-drug and scaffold for both arms, with degradation against each arm's own benchmark mean |
| `run_dense_additive.py` | Dense softmax with the additive decode: exactness without sparsity, the control for the counterfactual result |
| `ligand_dependence.py` | Jaccard overlap across folds and budgets against a size-matched random null, which separates "selects the same windows" from "selects more windows" |
| `compare_jaccard.py` | Hands one model's selections to two sampling procedures plus an exhaustive referee, for when two scripts disagree about the same checkpoint |
| `residual_profile.py` | Where a catastrophic MSE comes from: residual percentiles, the share of squared error held by the worst k predictions, and how far predictions fall outside the labels |
| `progress.py` | What is training, how far along, and whether it is still alive. Reads `last.pt`, so it works from a fresh terminal and after a reboot |
| `test_ib.py` | Property tests |
| `verify_numpy.py` | Independent NumPy cross-check of the core maths |
| `verify_theory.py` | Propositions 1–9: exactness, Shapley identity, marginals, composition |
| `verify_generalization.py` | Rademacher complexity against budget `k` and sample size `n` |
| `verify_identifiability.py` | Adversarial attention map under a pooled decoder; straight-through gradient alignment |
| `drugban_upstream/` | DrugBAN's original files, vendored unchanged, for the baseline audit. Needs `dgl` + `dgllife`; nothing else here does |
| `preflight.py` | Three-minute check that a session is set up correctly, before committing hours to it |
| `run_davis.py` | The full Davis queue, resumable across session-limited free GPUs |
| `run_tune.py` | Single-factor hyperparameter sweep, selected on validation only, `--patience` tags its own results |
| `run_final.py` | The five canonical folds at the tuned setting, with the audit on |
| `run_control.py` | The pooled decoder on shared encoders: the controlled comparison |
| `pooled_decoder.py` | DrugBAN's BANLayer and MLP head, masked, with deletion support |
| `run_deepdta.py` | DeepDTA retrained on our splits, runs on a free GPU |
| `audit_run.py` | Deletion audit on an existing checkpoint, in seconds rather than retraining for hours |
| `keepawake.py` | Stops Windows sleeping underneath an unattended run |
| `collect_results.py` | Turns finished runs into summary tables and LaTeX fragments |
| `notebooks/` | Colab notebook |
| `figures/` | Generated figures (see below) |

---

## Verified

`test_ib.py` — **8/8 passing**, PyTorch 2.14.1:

| Property | Result |
|---|---|
| α-entmax yields exact zeros | 97.8% zeros vs 0.0% for softmax |
| **Additive deletion is exact** | max residual `1.49e-08` |
| Pooled decoder violates the same bound | residual `5.23` pKd — the bound does not hold |
| Deletion audit discriminates | AFS `+0.68` true vs `−0.04` random |
| Padding never selected | 0.0 mass on padded atoms/residues |
| Top-k budget respected | support = k exactly, every sample |
| Gradients reach `v_proj` | all three selection modes |
| NumPy ↔ PyTorch agreement | `< 6e-16` |
| Chunked vs dense decoding | bit-identical, 16× less memory |

---

## Findings from building this

**1. Two bugs that pass the obvious tests.**
α-entmax's bisection was inverted (`s(τ)` decreases in τ, so `s < 1` must
lower the upper bound). It still converged — to the wrong root — and returned
a **single non-zero entry regardless of input scale**. The model would have
trained, the loss would have fallen, sparsity would have looked spectacular,
and the bottleneck would have been an argmax keeping one contact. The
additive-exactness test passed throughout, because exactness is a property of
the *decoder*, not the *selection*.

Separately, support depended on embedding width (logit std ≈ 15 at
`H_DIM=16`, ≈ 133 at `H_DIM=128`), which would silently confound every budget
sweep. Fixed by standardising logits per (sample, head) over unpadded pairs.

After the fix, temperature maps predictably onto sparsity:

| temp | support |
|---|---|
| 0.5 | 1% |
| 0.7 | 3% |
| 1.0 | 15–17% |
| 1.5 | 66% |
| 2.0 | 83% |

**Watch `val_support` during training.** If it collapses toward 1, the
explanations are empty no matter what the loss says.

**2. Davis contains contradictory labels.**
Davis lists 442 protein *entries* but only 379 unique *sequences*. Isoforms
and mutants with identical sequences collapse onto the same key once you
index by sequence text — which is what a sequence-based model actually sees:

| | Davis | KIBA |
|---|---|---|
| duplicate (drug, sequence) groups | 1,224 | 473 |
| of those, with **disagreeing** labels | 546 | 288 |
| worst disagreement | 4.75 pKd | 2.78 |
| rows affected | 9.6% | 0.6% |
| implied MSE floor | **0.032** | 0.001 |

Published Davis MSE is typically 0.20–0.25, so roughly 13–16% of the
remaining error is irreducible for any sequence-based model. `splits.py`
reports this (`audit_duplicates`) and can collapse it (`deduplicate`).

**3. Random splits on Davis leak everything.**
The matrix is dense and there are only 68 distinct drugs, so a random split
puts **100% of test drugs and 100% of test targets** in training, plus 16.9%
outright duplicate pairs. Cold and scaffold regimes are the only meaningful
ones here.

**4. On Davis, the scaffold split is redundant.**
All 68 Davis compounds have **distinct** Bemis–Murcko scaffolds (no
scaffold is shared by two drugs), so a scaffold split reduces to a
cold-drug split — the two produce identical metrics, which is how the
redundancy was noticed. Use KIBA for a meaningful scaffold evaluation:
2,000 sampled compounds map to 1,160 scaffolds there. Reporting both
regimes on Davis as if they were independent evidence would be
double-counting.

**5. Chunking bounds inference memory, not training memory.**
`_pair_contributions` splits the pair decode over the residue axis, which
caps the live working set at `B x H x V x chunk x 2D`. Under autograd that
cap does not hold: every chunk's activations stay alive until backward, so
they add back up to the unchunked total. Measured at V=290, Q=1200, D=128,
B=4: **0.77 GB** with `no_grad` against **4.14 GB** with gradients. The
analytic figure describes inference and is the wrong number to size a GPU
against.

`IB.CHECKPOINT_CHUNKS` (default `true`) recomputes each chunk during
backward instead of storing it. That restores the bound during training for
one extra forward pass over the pair MLP:

| batch | checkpointing off | on |
|---|---|---|
| 4 | 4.14 GB | **1.05 GB** |
| 32 (default) | out of memory at 7 GB | **3.24 GB** |

Loss and summed parameter gradients are unchanged to ten and eight
significant figures, so this is exact, not an approximation. Without it the
default `BATCH_SIZE: 32` needs roughly 30 GB and will only fit on an A100
40GB or larger; with it the same config trains on a 12 GB card.

**6. The deletion test alone does not separate the two architectures.**
This one revised the research framing, and it only appeared once the
deletion fractions were log-spaced rather than linear.

| | IB-DTA (additive) | Pooled (DrugBAN-style) |
|---|---|---|
| AFS | **+0.758** | **+0.759** |
| polarity | +1.000 | +1.000 |
| additive bound | exact (`9.5e-07`) | violated (`4.79` pKd) |

Both models' attention magnitudes rank contacts by importance perfectly
well — the pooled model is *not* producing arbitrary explanations. So a
paper framed purely around "do deletion curves beat chance?" would find
no difference and have nothing to report.

What separates them is **calibration, not ranking**: the pooled model
cannot tell you *how much* a contact is worth, only which contacts matter
more than others. Its attributed magnitude is off by ~4.8 pKd, a 7-order-
of-magnitude gap in relative residual.

The implication for the paper: lead with **exactness**, and treat AFS as a
necessary-but-not-sufficient screen. Had the fractions stayed linear, the
step-function curves would have hidden this entirely.

---

## Reproducing the full experiments

The Davis queue is 40 runs: three split regimes at five seeds (three
for random), one scaffold run, a seven-point budget sweep at three seeds,
and five canonical folds. Roughly 100 GPU-hours on a T4. `run_davis.py`
skips runs that already have a `test_metrics.json`, so re-running the same
command in a new session continues rather than restarts.

```bash
python preflight.py                       # 3 min; do this first
python download_data.py --datasets davis
python splits.py --csv datasets/davis/full.csv --out datasets/davis
python benchmark_split.py --datasets davis
python run_davis.py --hours 11 --out ./results
python collect_results.py --out ./results
python run_davis.py --list --out ./results     # what is left
```

Then the tuning pass and the final folds:

```bash
python run_tune.py                             # sweep, validation only
python run_tune.py --report                    # the table above
python run_final.py                            # five folds at the winner
python run_final.py --list                     # the paper row, formatted
```

`run_tune.py` never evaluates the test set (`--skip-test`), so a tuning
log cannot influence the choice even by being read. `run_final.py` turns
the test evaluation and the deletion audit back on.

Then the baseline arms, which do not depend on each other and can run on
different machines:

```bash
python run_control.py                          # pooled decoder, 10 runs
python run_deepdta.py --out ./result           # DeepDTA, 5 folds
```

On Windows, run long jobs through Task Scheduler as SYSTEM rather than
from a console. A console job dies with its login session, and the
machine will sleep underneath it unless something holds a power request;
`keepawake.py` asserts one, which `powercfg /requests` can confirm.

Split by group across two GPUs with `--only seeds` and
`--only frontier benchmark scaffold`. In a notebook the whole launch must
be one line: each `!` runs its own shell, so a `wait` on its own line has
no children and the session ends, killing both jobs.

Each run writes `test_metrics.json` (with AFS and the exactness residual),
`history.csv`, `config_used.json` and `best.pt`. Throughput is 176 s/epoch
on a T4 at full scale.

---

## Figures

Generated by `run_experiments.py` from whatever runs are present in
`results/`. The paper's figures are built separately by
`make_measured.py`, which reads only the full-scale summary and refuses to
invent anything.

| Figure | Shows |
|---|---|
| `e0_leakage.png` | How much of each test set the model has already seen |
| `e1_splits.png` | Accuracy across the four split regimes |
| `e2_frontier.png` | Faithfulness–accuracy frontier over the budget sweep |
| `e3_deletion_curves.png` | Deletion curves: additive vs pooled |
| `e3_exactness.png` | Whether |Δprediction| equals attributed importance |
| `e4_support_dynamics.png` | Support size during training (collapse watch) |
| `e5_temperature.png` | Temperature → sparsity calibration (analytic, exact) |
| `e6_ablations.png` | Selection mode and adaptive budget |

---

## Auditing other models

The audit is model-agnostic and is the contribution that stands on its own —
it needs no new architecture, only the willingness to test published claims.

```python
import patch_ban; patch_ban.apply()          # makes DrugBAN deletable
import faithfulness as FA
from faithfulness import DrugBANAdapter

a = DrugBANAdapter(drugban_model, bg_d, v_p)
print(FA.format_report("DrugBAN", FA.audit(a.predict_fn(), a.importance())))
```

If published interpretable DTA models score AFS near zero, that is a result
whether or not IB-DTA wins on accuracy.

---

## Running unattended

Training here survives power cuts rather than avoiding them. Three pieces
make that work, and they were all added after losing days to the
alternative.

**Resume is the default.** `train_ib.py` writes `last.pt` after every
epoch (temp file, fsync, rename) and keeps the previous epoch's copy as
`last.prev.pt`. A queue restarted after a cut loses the epoch that was in
flight, not the run. `config_used.json` is written *before* the first
epoch as well as after the last, so an interrupted run can still be
rebuilt at the right width.

**One instance only.** Each queue takes a lock file carrying its pid. A
second start finds a live owner and exits pointing at `progress.py`; a
stale lock left by a power cut is taken over after checking the pid is
dead. Two queues training one directory produces a checkpoint that
exists, loads and resumes while carrying weights from neither run, which
cost this project a KIBA fold before the lock existed.

**Restart at boot.** A Windows scheduled task running as SYSTEM with
`/sc onstart` starts the queue with nobody logged in:

```
schtasks /create /tn IBDTA_resume /tr "cmd /c cd /d D:\LAB\ib-dta && \"C:\path\to\python.exe\" run_dense_additive.py --folds 0 1 >> D:\LAB\ib-dta\queue_log.txt 2>&1" /sc onstart /delay 0003:00 /ru SYSTEM /rl HIGHEST /f
```

Use the **absolute** interpreter path. A per-user Python under
`C:\Users\<name>\AppData\...` is not on SYSTEM's PATH, so bare
`python` fails instantly and the task leaves nothing but
`'python' is not recognized` in the log. Check `Power Management` in
`schtasks /query /v`: the default refuses to start on battery, and a UPS
with a USB cable makes Windows think the machine is on one.

Watch it from any terminal:

```
python progress.py --active        # epoch, bar, best val, age, ETA
python progress.py --active --watch
powershell -Command "Get-Content queue_log.txt -Tail 15"
```

The column that matters is **age**, the time since `last.pt` was written,
checked against the mean epoch time. A run whose machine lost power looks
identical to a healthy one by every other measure: the directory is
there, the checkpoint loads, the epoch number is plausible. Only the
clock gives it away. Note the ETA targets the early-stop horizon
(`best_epoch + patience`), not `MAX_EPOCH`, because nothing here has ever
reached the ceiling.

## Known limits


1. **Memory.** `IB.CHUNK_Q` bounds the pair decoder at inference; during
   training you also need `IB.CHECKPOINT_CHUNKS: true`, which is the
   default. See finding 5 — the analytic figure is the wrong number to
   size a GPU against. If you still OOM, lower `CHUNK_Q` or the batch size.
2. **The strongest baselines are quoted, not re-run.** Two arms are
   measured on both datasets: the pooled decoder on shared encoders
   (`run_control.py`) and a DeepDTA reimplementation on the same splits
   (`run_deepdta.py`). Together they split the gap into a decode cost and
   an encoder deficit. MGraphDTA and NHGNN-DTA are not retrained, so the
   0.124 to the top of the Davis table remains an upper bound and is a
   distance between protocols rather than a difference on shared rows.
   The counterfactual evaluation that would test whether exact
   attribution is *actionable* rather than merely exact is tooled and
   awaiting a run.
3. **Protein attribution is at 16-residue resolution.** The CNN crops 15
   positions, so an attributed index covers a window rather than a
   residue. The binding-site numbers are window-level and are not
   comparable with residue-level co-crystal contact recall; motif
   coverage is 77–79%, so absolute enrichment describes the resolvable
   subset. The paired comparison between decoders does not depend on
   which subset that is.
4. **Stability depends on the dataset, in both directions.** Davis:
   additive spans 0.0866 across folds against pooled 0.0169. KIBA:
   additive 0.0166 against pooled 0.5699. Quoting either in isolation
   misrepresents it.
5. **Heads.** More heads means a larger effective support and a weaker
   bottleneck. Keep `HEADS` at 1–2 unless ablating it.
6. **Early stopping is a protocol choice, not a convenience.** On
   cold-target at the shipped width the best epoch was 17 of 50 and
   validation MSE rose monotonically from about epoch 23, so a tight
   patience costs nothing there. Across the sweep the best epoch ranges
   from 43 to 155, so one patience setting truncates some configurations
   and not others, which is a confound rather than a saving. A result
   measured at one patience is not comparable with one measured at
   another, so `run_tune.py` and `run_final.py` both put the value in the
   run's tag and write to separate directories.
7. **Seed counts vary and are stated.** The split regimes carry three to
   five seeds, the budget sweep three per point, and the scaffold row one.
   `collect_results.py` marks any cell backed by fewer than five.
8. **A damaged checkpoint can look like a result.** One KIBA fold
   reported MSE 2.5183 at CI 0.832: ranking intact, calibration
   destroyed, which is a partly written `best.pt` and not a worse model.
   `train_ib.py` now writes `best.pt` atomically with fsync, keeps the
   previous generation, discards an inherited best score whose weights
   will not load, and reruns the loaded checkpoint on the validation set
   before computing any test metric, aborting on mismatch. If you are
   running on hardware that loses power, pull at least commit `ff3ef61`.
9. **The sweep ran one seed per configuration.** That is enough to rank
   candidates coarsely and not enough to trust the ranking: the measured
   seed-to-seed sd of 0.043 is wider than most of the spread across the
   sweep. The capacity result survives because it was confirmed on all
   five folds afterwards, which is a paired comparison on the same data
   rather than one draw. `--confirm` reruns a named configuration across
   seeds for anything where that confirmation is not available.

---

## License

MIT — see `LICENSE`, which carries the DrugBAN attribution and dataset
provenance notices.
