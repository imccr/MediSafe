# MediSafe Nepal — Every Graph Explained (Defense Prep)

> A plain-language walkthrough of **every graph** we produced, for **both models**:
> the **KnowDDI GNN** (predicts the *type* of interaction) and the **XGBoost
> severity model** (predicts *how serious* it is). For each graph: what it shows,
> **why it looks the way it does**, what it means, and the **questions a panel is
> likely to ask** — with ready answers.
>
> Last updated: **2026-12-21**.

---

## 0. The 30-second summary (memorise this)

| | **GNN (interaction type)** | **Severity (XGBoost)** |
|---|---|---|
| Task | pick 1 of **86** interaction types | pick 1 of **3** levels (Major/Moderate/Minor) |
| Test size | 38,528 pairs | 7,588 pairs |
| Headline accuracy | **93.75%** | **92.0%** |
| Macro-F1 | **0.916** | **0.851** |
| Best single number | test ROC-AUC **0.9994** | ROC-AUC ~**0.97** per class |
| Main weakness | a few **rare** interaction types | the **Minor** class (recall 0.69) |

Two models, two different jobs. The GNN says *what* happens; XGBoost says *how bad* it is.

---

# PART A — THE GNN (KnowDDI) GRAPHS

Setup that explains all the shapes below: **50 epochs**, 2-hop subgraphs,
embedding size 32, learning rate 0.005, batch size 256, 86 classes.
Graphs live in `docs/gnn/`.

---

## A1. Training Loss vs Epoch — `c_1_training_loss.png`
![GNN training loss](docs/gnn/c_1_training_loss.png)

**What it shows:** how "wrong" the model is on the training data, each epoch.
Loss falls from **0.76 → 0.11**.

**Why it looks like this — a sharp "L" shape:** the first 2–3 epochs plunge almost
vertically (0.76 → 0.27), then the curve flattens. That's the normal learning
story: at the start the model knows nothing, so the easy patterns are picked up
fast and give huge gains; after that only harder, rarer cases remain, so progress
slows and the curve bends into a plateau.

**What it means:** training is **healthy and converged** — by epoch ~40 the line is
almost flat, meaning more epochs wouldn't help much. No spikes or jumps = stable
training (good learning rate).

**Likely question — "How do you know it converged?"**
*"The loss flattens near 0.11 and stops improving after ~epoch 40, so the model has
stopped learning new things — extra epochs would only risk overfitting."*

---

## A2. Validation Macro-F1 vs Epoch — `c_2_val_macro_f1.png`
![GNN val macro-F1](docs/gnn/c_2_val_macro_f1.png)

**What it shows:** the score on **unseen** validation data each epoch. Macro-F1
treats **all 86 classes equally** (so rare classes count as much as common ones).
Rises from **0.76 → ~0.915**.

**Why it looks jagged/wobbly:** validation is measured on a *different* set of pairs
than training, and across 86 classes the rare ones swing the macro-average up and
down epoch to epoch. The bumps are normal noise, **not** instability — the overall
trend is clearly upward then flat.

**What it means:** the model **generalises** — it scores ~0.91 on data it never
trained on. The flattening after ~epoch 25 is where we effectively "stop gaining."

**Likely question — "Why is it noisy?"**
*"Macro-F1 averages all 86 classes equally; the rare types have few validation
examples, so one or two pairs flipping changes their F1 a lot. The trend is what
matters, and it's stable around 0.91."*

---

## A3. Train vs Validation Macro-F1 (Overfitting Check) — `c_3_train_vs_val_macro_f1.png`
![GNN train vs val](docs/gnn/c_3_train_vs_val_macro_f1.png)

**What it shows:** the two previous curves on **one axis** — train (blue, ~0.97) vs
validation (orange, ~0.915).

**Why there is a small gap:** the model always does a little better on data it has
*seen* (train) than on new data (validation). Our gap is only **~0.05**, and the two
lines move **in parallel** — both plateau, neither diverges.

**What it means — the single most important training graph:** **no meaningful
overfitting.** Overfitting would look like the blue line climbing while the orange
line *falls*; here they stay close and both flatten. So the model learned real,
general patterns, not memorised answers.

**Likely question — "Did your model overfit?"**
*"No. The train–validation gap is only about 0.05 and the validation curve never
turns downward — it plateaus alongside training. That's the signature of a model
that generalises."*

---

## A4. Micro-F1 & Cohen's Kappa vs Epoch — `c_4_micro_f1_kappa.png`
![GNN micro-F1 and kappa](docs/gnn/c_4_micro_f1_kappa.png)

**What it shows:** two more validation scores. **Micro-F1** (blue, ~0.94) counts
every pair equally (so common classes dominate). **Cohen's Kappa** (orange, ~0.926)
measures agreement **above random chance**.

**Why both are high and close:** micro-F1 being higher than macro-F1 (0.94 vs 0.915)
tells us the model is a bit better on the **common** classes than the rare ones —
expected. Kappa near 0.93 is in the "almost perfect agreement" band.

**What it means:** the accuracy is **not luck.** With 86 classes, random guessing
gives ~1% kappa; ours is 0.93, meaning the model is doing genuine work.

**Likely question — "Isn't high accuracy easy with imbalanced data?"**
*"That's exactly why we report Kappa (0.93) and macro-F1 (0.92), not just accuracy.
Kappa corrects for chance and class imbalance, and it's still very high."*

---

## A5. Per-Class F1 across 86 DDI Types — `c_5_per_class_f1.png`
![GNN per-class F1](docs/gnn/c_5_per_class_f1.png)

**What it shows:** one bar per interaction type, sorted best → worst. **Most bars sit
at 0.9–1.0**; only the last handful drop (down to ~0.52 and one at 0).

**Why the tail drops:** the low bars are the **rarest** interaction types. Examples:
- type 25 → F1 **0.00**, but only **1** test example (get that one wrong = zero)
- type 79 → F1 0.52, **12** examples
- type 10 → F1 0.60, 62 examples

With so few examples, the model has little to learn from, and the score is very
sensitive. Meanwhile the big classes score high: type 48 (12,232 examples) → 0.96,
type 46 (6,897) → 0.93.

**What it means:** performance is **excellent across the board except for a few rare
types** — and those rare types barely occur in practice, so they move the overall
number very little. This is the honest, expected shape for 86 imbalanced classes.

**Likely question — "Why is one class at zero?"**
*"That class has a single test pair. One mistake makes its F1 zero, but it's
statistically negligible — it's not a model failure, it's a tiny-sample artifact."*

---

## A6. Confusion Matrix (86 types) — `c_6_confusion_matrix.png`
![GNN confusion matrix](docs/gnn/c_6_confusion_matrix.png)

**What it shows:** an 86×86 grid. Rows = true type, columns = predicted type. A
**bright diagonal** = correct predictions; off-diagonal = mistakes.

**Why it looks almost empty with a glowing diagonal line:** nearly all the "mass"
sits on the diagonal (true = predicted). The two brightest cells (yellow/green) are
the **biggest classes** (types ~47/48 and 46) simply because they have the most
pairs — bright = high count, not high error. The background is dark purple (near
zero) almost everywhere off-diagonal.

**What it means:** the model rarely confuses one interaction type for another. The
few faint off-diagonal smudges are between **related** types (e.g. "serum
concentration increased" vs "metabolism decreased" — mechanistically similar), which
is a *sensible* kind of mistake.

**Likely question — "Where does it make mistakes?"**
*"Almost nowhere — the matrix is diagonal. The few confusions are between
biologically related interaction types, which even an expert might phrase either
way."*

---

## A7. Accuracy vs Epoch — `c_7_accuracy.png`
![GNN accuracy](docs/gnn/c_7_accuracy.png)

**What it shows:** plain validation accuracy, **0.886 → 0.938**.

**Why it rises then flattens:** same learning story as the loss — fast early gains,
then a plateau near **93.8%**. Small wiggles at the top are normal epoch-to-epoch
noise.

**What it means:** on any random pair, the model names the correct interaction type
out of 86 about **94%** of the time.

**Likely question — "Is 94% out of 86 classes believable?"**
*"Yes, because the knowledge graph gives the model strong signal — a drug's
neighbours (targets, pathways, known interactions) heavily constrain what type an
interaction can be. ROC-AUC of 0.999 backs this up."*

---

## A8. ROC Curve (One-vs-Rest) — `c_8_roc_curve.png`
![GNN ROC](docs/gnn/c_8_roc_curve.png)

**What it shows:** the trade-off between catching true positives and raising false
alarms, averaged over all 86 classes. **Micro-AUC = 1.000, Macro-AUC = 0.999.**

**Why the curve hugs the top-left corner:** a perfect classifier goes straight up
the left edge then across the top; random guessing is the diagonal dotted line. Our
curve is pinned to the top-left — almost perfect **separation** between classes.

**What it means:** the model's **confidence scores** are highly trustworthy — when it
is sure, it's right. AUC ~1.0 means ranking any correct pair above an incorrect one
almost always succeeds.

**Likely question — "AUC 0.999 looks too good — is it leakage?"**
*"No. AUC is high because the task is well-separated in the knowledge graph, and
because many classes are easy. We cross-check with macro-F1 (0.92) and the per-class
chart, which honestly show the few hard rare classes — a leaked model wouldn't have
any weak classes at all."*

---

## A9. Validation PR-AUC vs Epoch — `c_9_auc_vs_epoch.png`
![GNN PR-AUC](docs/gnn/c_9_auc_vs_epoch.png)

**What it shows:** Precision-Recall AUC per epoch, **0.87 → 0.96**. (Title notes
ROC-AUC can't be computed per validation *batch*, so the final **test** ROC-AUC
0.9994 is stated instead.)

**Why PR-AUC (not just ROC) matters here:** PR-AUC is the **stricter** metric under
class imbalance — it focuses on the rare (positive) classes and punishes false
positives harder than ROC does. Ours still reaches 0.96.

**What it means:** even by the tough, imbalance-aware metric, the model is strong —
this is the number to quote if a reviewer says "ROC-AUC is too easy."

**Likely question — "Why show PR-AUC as well?"**
*"Because with imbalanced classes ROC-AUC can look optimistic. PR-AUC is the
conservative check, and at 0.96 it confirms the result holds up."*

---

### A-bonus. The honesty slide: Nepal held-out edges
Not a graph, but in `nepal_metrics.json`. On the **109 Nepal-specific** interactions
held out of training, accuracy is **87.2%** / macro-F1 **0.80** — lower than the
93.8% overall, across only 21 classes.

**Why it's lower, and why that's the right thing to report:** these are the hardest,
most novel edges (the whole point of the Nepal project). The honest framing:
*"On the toughest held-out Nepal interactions we still get 87% — expectedly below the
overall 94%, which proves the overall number isn't hiding an easy-data illusion."*

---

# PART B — THE SEVERITY (XGBoost) GRAPHS

Setup: **3 classes** (Major/Moderate/Minor), 7,588 test pairs, trained on DDInter.
Graphs live in `docs/severity/`.
Remember the class imbalance: **Moderate 5,395 / Major 1,878 / Minor 315**.

---

## B1. Training & Validation Loss — `xgboost_smooth_loss.png`
![severity loss](docs/severity/xgboost_smooth_loss.png)

**What it shows:** multi-class log-loss over boosting rounds. **Training** (blue)
keeps falling toward ~0.03; **validation** (orange) falls then flattens at **~0.24**.

**Why the two lines separate after ~500 rounds:** training loss can always keep
dropping (the model can memorise the training set), but validation loss levels off
once the model has learned all the *generalisable* signal. The widening gap is the
model starting to fit noise it can't transfer.

**What it means:** mild, **controlled** overfitting. Crucially the validation line
goes **flat, not upward** — so the extra training rounds don't *hurt* generalisation,
they just stop helping. Early stopping (patience 40) picks the point where validation
stopped improving.

**Likely question — "There's a gap — did it overfit?"**
*"The gap is expected for boosted trees. What matters is the validation loss is flat,
not rising, and we used early stopping on validation log-loss to keep the best point.
So we captured the generalisation and stopped before it degraded."*

---

## B2. Confusion Matrix (XGBoost) — `confusion_xgboost.png`
![severity confusion](docs/severity/confusion_xgboost.png)

**What it shows:** 3×3 grid of true vs predicted severity.

| true ↓ / pred → | Major | Minor | Moderate |
|---|---|---|---|
| **Major** | **1646** | 7 | 225 |
| **Minor** | 8 | **217** | 90 |
| **Moderate** | 221 | 55 | **5119** |

**Why the diagonal dominates but Minor leaks:** the big diagonal numbers = correct.
The notable off-diagonal cells are **Minor→Moderate (90)** and **Moderate→Minor (55)**
and **Major↔Moderate (225 / 221)**. These are **adjacent** severity levels — the
model confuses *neighbours*, never opposites.

**The single most reassuring cell for a safety tool:** **Major→Minor = only 7.**
The most dangerous mistake (calling a serious interaction trivial) almost never
happens. When the model errs on a Major pair, it says "Moderate" (225), which still
flags caution.

**What it means:** errors are "off by one level," not catastrophic. Minor is the
weakest row because it has the fewest training examples (315).

**Likely question — "What's your most dangerous error and how often?"**
*"Calling a Major interaction 'Minor' — and it happens 7 times out of 1,878 Majors
(0.4%). Our errors overwhelmingly land on the safe side, flagging Moderate instead."*

---

## B3. ROC Curves (One-vs-Rest) — `roc_xgboost.png`
![severity ROC](docs/severity/roc_xgboost.png)

**What it shows:** one ROC curve per severity class. **Major AUC 0.976, Minor 0.974,
Moderate 0.965** — all hug the top-left.

**Why all three are close and high:** the three curves being tightly bunched means
the model separates **all three** classes well — not just the easy majority one.
Moderate is slightly lowest because, as the "middle" severity, it overlaps the other
two at the edges.

**What it means:** the model's ranking of pairs by severity is reliable across every
class, imbalance notwithstanding. AUC ~0.97 is strong.

**Likely question — "Does the rare Minor class actually work?"**
*"Yes — Minor's AUC is 0.974, basically tied with Major. The ranking quality is fine;
Minor's lower *recall* (0.69) is a threshold/count issue, not a separability issue."*

---

## B4. Results Table — `results_xgboost.png`
![severity results](docs/severity/results_xgboost.png)

**What it shows:** the final scorecard.

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| Major | 0.88 | 0.88 | 0.88 | 1878 |
| Minor | 0.78 | **0.69** | 0.73 | 315 |
| Moderate | 0.94 | 0.95 | 0.95 | 5395 |
| **accuracy** | | | **0.92** | 7588 |
| **macro avg** | 0.87 | 0.84 | **0.85** | 7588 |

**Why accuracy (0.92) > macro-F1 (0.85):** accuracy is lifted by the huge, easy
Moderate class; macro-F1 weights all three equally, so it's pulled down by weak
**Minor** (F1 0.73). We quote **both** on purpose.

**Why Minor recall is the lowest number (0.69):** only 315 Minor examples to learn
from, and Minor sits "between" the other two severities, so ~29% of Minors get
absorbed into Moderate. This is the model's honest weak spot.

**What it means:** strong overall (Major and Moderate both ≥0.88 F1); the one caveat
to state up front is Minor. And for a safety tool, under-calling *Minor* is the
**least** harmful error.

**Likely question — "Why report macro-F1 if accuracy is higher?"**
*"Because accuracy alone is misleading under imbalance — predicting everything
'Moderate' would already score ~71%. Macro-F1 (0.85), balanced accuracy (0.84) and
the per-class table are what prove the model handles all three severities, not just
the common one."*

---

# PART C — CROSS-CUTTING QUESTIONS (both models)

**"Your numbers are very high. Did you leak the test set?"**
No. Three safeguards: (1) fixed train/valid/**test** splits, scored only on the held
test set; (2) both models show **honest weak spots** (rare GNN classes; the Minor
severity class) — a leaked model would be perfect everywhere; (3) the GNN's harder
**Nepal held-out** edges score lower (87%), as real generalisation should.

**"How did you handle class imbalance?"**
GNN: report macro-F1, Kappa and PR-AUC (not just accuracy). Severity: balanced sample
weights in training, stratified splits, and evaluation by balanced-accuracy +
macro-F1 + per-class confusion. (Full detail in `PROJECT_NOTES.md`.)

**"Which error is most dangerous, and how often?"**
Severity Major→Minor (serious called trivial): **7 / 1,878 = 0.4%**. Errors skew to
the safe side (Major→Moderate).

**"Why two separate models?"**
Different questions, different data. The GNN uses the **knowledge graph** to name the
interaction *type*; XGBoost uses **drug embeddings** to grade *severity* from DDInter.
Decoupling lets each use the best data for its job.

**"What would you improve?"**
Severity Minor recall (try SMOTE / threshold tuning); the drug-name bridge that
currently limits severity coverage to ~69% of graph drugs; and tuning the GNN's
confidence threshold on validation.

---

## How to improve the rare classes (both models)

Both models' weak spot is the **same root cause: too few examples in the rare
classes** (GNN rare interaction types; severity's Minor class). You cannot invent
real interactions, but you can make the rare classes count for more. Options:

**A. More real data (best, hardest)**
- Pull any unused DrugBank / DDInter pairs of the rare types.
- **Merge near-identical interaction types** — 86 is fine-grained; some rare types
  are almost the same effect, so collapsing them raises per-class sample counts.
  Needs a domain decision.

**B. Oversample / synthesize**
- **XGBoost:** **SMOTE** on the *train split* — synthesize new Minor/rare
  feature-vectors by interpolation (imblearn already installed).
- **GNN:** can't SMOTE raw graphs, but **oversample rare-type edges** (duplicate
  them in the training edge list).

**C. Reweight the loss (cheapest)**
- **XGBoost:** already uses `balanced` sample weights — can push rare classes harder.
- **GNN:** add **class weights to the cross-entropy** so rare types contribute more
  gradient. This is the single most direct GNN fix.

**D. Threshold tuning (serving-time, no retrain)**
- Lower the decision threshold for rare / dangerous classes so they are predicted
  more readily (trades precision for recall).

**Recommended:** GNN → **class-weighted loss**; XGBoost → run the **SMOTE**
experiment and compare macro-F1 + Minor/Major recall.

> ⚠️ **Honest caveat:** with only 1–2 test samples in the rarest GNN types, no
> method gives a *reliable score* for them — resampling helps the model *learn*
> them, but you still can't *measure* them well. The real fix is **more data or
> merging classes**, not just resampling.

---

## Where the files are
- GNN graphs: `docs/gnn/c_1 … c_9 .png`
- Severity graphs: `docs/severity/*.png`
- GNN numbers: `knowddi-kg-builder/results_checkpointC/nepal_metrics.json`, `metrics.csv`
- Severity numbers: baked into `results_xgboost.png` + `notebooks/xgboost-ddinter.ipynb`
