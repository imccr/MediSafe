# MediSafe Nepal — Severity Model (XGBoost)

> Everything about the **severity** half of MediSafe Nepal: what it predicts,
> how it was trained, the exact code that serves it in the app, and the result
> graphs we obtained. Written so a teammate can understand, re-train, or debug it
> without any extra context.
>
> Last updated: **2026-12-18**

---

## 1. What "severity" means here, and why it is a separate model

MediSafe Nepal answers **two different questions** about every pair of medicines,
with **two independent models**:

| Question | Model | Output |
|----------|-------|--------|
| *What kind* of interaction is it? | **KnowDDI GNN** | 1 of 86 interaction types + confidence |
| *How serious* is it clinically? | **XGBoost (this doc)** | **Major / Moderate / Minor** + probability |

The GNN tells you the *mechanism* ("drug A decreases the metabolism of drug B").
It does **not** tell you how dangerous that is. A pharmacist needs the danger
level to triage — a "Major" pair must be acted on, a "Minor" one usually not.
That clinical label comes from **DDInter**, a curated DDI severity database, and
we learn it with a gradient-boosted tree model (XGBoost).

The two models are deliberately decoupled: the GNN runs on the knowledge graph;
the severity model runs on **per-drug embeddings** and is **pair-level** (it does
not even use the GNN's predicted interaction type — see `predict(rel_id, ...)`
where `rel_id` is ignored).

---

## 2. The data: DDInter

- Source: the **DDInter** dataset (Kaggle: `lokeshyadav3/ddinter`), two CSVs:
  - `drug_details.csv` — one row per drug, with pre-computed embeddings.
  - `ddinteractions_details.csv` — one row per drug–drug pair, with its
    severity **Category** (Major / Moderate / Minor) and PK/PD descriptors.
- The severity label (`Interaction Category`) is the **target** (`y`).
- Class balance is **very skewed** — Moderate dominates, Minor is rare:

  | Class | Test-set support |
  |-------|------------------|
  | Moderate | 5,395 |
  | Major | 1,878 |
  | Minor | 315 |
  | **Total test** | **7,588** |

  This imbalance is handled at training time with **balanced sample weights**
  (see §4), and it is why **Minor** is the weakest class in the results (§6).

---

## 3. The features — a 1,813-dimensional vector per pair

Each training example is **one drug pair**, turned into a single feature vector.
Its layout (defined identically in the notebook and in `severity.py`):

```
                                                            dims
┌───────────────────────────────────────────────────────┐
│ tabular descriptors (NaN at inference)                 │   21
│   • Interaction Category one-hot ................  7    │
│   • PK_Vector (pharmacokinetic) ................  5    │
│   • PD_Vector (pharmacodynamic) ................  9    │
├───────────────────────────────────────────────────────┤
│ ChemBERTa embedding, drug A ....................  384   │
│ ChemBERTa embedding, drug B ....................  384   │
│ TxGNN embedding, drug A ........................  512   │
│ TxGNN embedding, drug B ........................  512   │
└───────────────────────────────────────────────────────┘
                                             TOTAL = 1,813
```

- **ChemBERTa** (384-d): a chemistry language-model embedding of each drug's
  molecular structure (SMILES).
- **TxGNN** (512-d): a therapeutic knowledge-graph embedding of each drug. Some
  drugs have **no** TxGNN embedding — those pairs can't be scored and fall back to
  "Unknown" (§5).
- The **21 tabular descriptors** (category one-hot + PK/PD) are present during
  *training* but are **filled with `NaN` at inference** in the app, because at
  serving time we only know the two drugs, not DDInter's hand-curated PK/PD
  descriptors for the specific pair. XGBoost handles NaN natively (it learns a
  default split direction), so this is intentional and safe — it mirrors the
  reference `notebooks/predict.py`.

> In code: `N_TABULAR = 7 + 5 + 9 = 21`, `CHEM_DIM = 384`, `TXGNN_DIM = 512`,
> `N_FEATURES = 21 + 2·384 + 2·512 = 1813`.

---

## 4. How the model was trained

Training lives in **`backend/notebooks/xgboost-ddinter.ipynb`** (run on Kaggle
with a GPU). It is "Approach 2": category one-hot + PK/PD + ChemBERTa/TxGNN,
standardized.

**Pipeline:**
1. Load the two DDInter CSVs.
2. Parse the stringified embedding columns back into float32 arrays
   (`parse_embedding`), build `chem_dict` / `txgnn_dict` keyed by `DDInterID`.
3. One-hot encode `Interaction Category` (7 classes); parse `PK_Vector` /
   `PD_Vector`.
4. For each interaction row, concatenate the 1,813-d `Feature_Vector`.
5. Label-encode the target `y` (**alphabetical → `Major, Minor, Moderate`** — this
   order matters, see §5).
6. **Stratified split**: 80 % train+val / 20 % test, then 10 % of the remainder as
   validation.
7. Compute **balanced sample weights** to counter class imbalance.
8. Train XGBoost with early stopping on the validation set.

**Model & hyperparameters** (from the notebook):

```python
model = XGBClassifier(
    objective="multi:softprob",
    num_class=N_CLASSES,            # 3
    n_estimators=10000,            # upper bound; early stopping picks the real count
    max_depth=5,
    learning_rate=0.05,
    reg_alpha=1.5,
    reg_lambda=3.0,
    subsample=1,
    colsample_bytree=...,
    eval_metric="mlogloss",
    tree_method="hist",
    device="cuda",
    early_stopping_rounds=...,
    random_state=42,
)
model.fit(
    X_train, y_train,
    sample_weight=compute_sample_weight("balanced", y=y_train),
    eval_set=[(X_train, y_train), (X_val, y_val)],
)
model.save_model(MODEL_OUTPUT_PATH)   # → ddi_severity_xgboost.json
```

Key choices and why:
- `multi:softprob` → gives a **probability per class**, which the app surfaces.
- `max_depth=5` + `reg_alpha/reg_lambda` → regularized, to resist overfitting on
  the 1,813-d input.
- `sample_weight="balanced"` → so the rare **Minor** class isn't ignored.
- **early stopping** on validation `mlogloss` → stops before overfitting; see the
  loss curves in §6.

---

## 5. How the model is served in the app (`severity.py`)

File: **`backend/severity.py`**. It wraps the trained model and turns two graph
drugs into a severity label. Full source:

```python
LEVELS  = ("Major", "Moderate", "Minor", "Unknown")  # display sort order + fallback
CLASSES = ("Major", "Minor", "Moderate")             # MODEL output order (LabelEncoder = alphabetical)
CHEM_DIM, TXGNN_DIM = 384, 512
N_TABULAR  = 7 + 5 + 9
N_FEATURES = N_TABULAR + 2 * CHEM_DIM + 2 * TXGNN_DIM  # 1813

class SeverityModel:
    def __init__(self, catalog=None):
        self.loaded = False
        self.catalog = catalog
        try:
            import xgboost as xgb
            self.model = xgb.XGBClassifier()
            self.model.load_model(config.SEVERITY_MODEL)     # ddi_severity_xgboost.json
            self.chem  = _load_pickle("chem_dict.pkl")       # DDInterID -> 384-d
            self.txgnn = _load_pickle("txgnn_dict.pkl")      # DDInterID -> 512-d
            self.names = {k.strip().lower(): ([v] if isinstance(v, str) else v)
                          for k, v in _load_pickle("drugname_to_ids.pkl").items()}
            self.loaded = True
        except (ImportError, OSError) as e:
            print(f"Severity model unavailable, reporting Unknown: {e}")

    def _ids(self, node_id):
        # map a graph node -> drug -> DDInter IDs that actually have both embeddings
        drug = self.catalog.get(node_id) if self.catalog else None
        if not drug:
            return []
        for term in drug["_search"]:   # DrugBank name first, then NLEM name/synonyms
            ids = [i for i in self.names.get(term, [])
                   if _embedding(self.chem, i, CHEM_DIM)  is not None
                   and _embedding(self.txgnn, i, TXGNN_DIM) is not None]
            if ids:
                return ids
        return []

    def _features(self, a, b):
        return np.concatenate([
            np.full(N_TABULAR, np.nan, dtype=np.float32),            # 21 tabular = NaN
            _embedding(self.chem,  a, CHEM_DIM),  _embedding(self.chem,  b, CHEM_DIM),
            _embedding(self.txgnn, a, TXGNN_DIM), _embedding(self.txgnn, b, TXGNN_DIM),
        ])

    def predict(self, rel_id, head, tail):
        """Returns (level, probability). rel_id is unused — severity is pair-level."""
        if not self.loaded:
            return "Unknown", None
        ids_a, ids_b = self._ids(head), self._ids(tail)
        if not ids_a or not ids_b:                 # a drug has no embedding
            return "Unknown", None
        # score BOTH orderings of every ID pair and average, so A+B == B+A
        X = np.stack([self._features(x, y) for a in ids_a for b in ids_b
                      for x, y in ((a, b), (b, a))])
        assert X.shape[1] == N_FEATURES
        proba = self.model.predict_proba(X).mean(axis=0)
        top = int(np.argmax(proba))
        return CLASSES[top], float(proba[top])
```

Things worth highlighting:

- **`CLASSES = (Major, Minor, Moderate)`** must match the training
  `LabelEncoder`'s alphabetical order, or the predicted class index would map to
  the wrong label. This is the single most important correctness detail.
- **Name → ID matching.** Graph drugs are matched to DDInter IDs **by name**
  (DrugBank name, then NLEM name / synonyms). A drug the app knows but DDInter
  doesn't → no IDs → **"Unknown"**. "Unknown" is a safe fallback, **never** a claim
  of safety.
- **Order invariance.** We feed both `(A,B)` and `(B,A)` and average the
  probabilities, so the result doesn't depend on which drug the user typed first.
- **Graceful degradation.** If `xgboost` isn't installed or a file is missing, the
  wrapper logs and sets `loaded = False`; every pair then returns "Unknown" and
  the app keeps working.

### Files it needs (all in `backend/models/`)
| File | What it is |
|------|-----------|
| `ddi_severity_xgboost.json` | the trained XGBoost model (~22 MB) |
| `chem_dict.pkl` | DDInterID → 384-d ChemBERTa embedding |
| `txgnn_dict.pkl` | DDInterID → 512-d TxGNN embedding |
| `drugname_to_ids.pkl` | drug name → list of DDInter IDs |

Health check confirms it's live: `GET /api/health → "severity_model_loaded": true`.

### Two-layer severity: model first, then template fallback (`checker.py`)

A pair can get its severity in **two ways**, tried in order:

1. **XGBoost model** (`source: "model"`) — the real per-pair prediction, using both
   drugs' ChemBERTa + TxGNN embeddings. Specific to *these two drugs*. Most precise.
2. **Template fallback** (`source: "template"`) — used when the model returns
   **"Unknown"** (a drug's embedding is missing — the name-bridge problem). Instead
   of giving up, the app looks up the GNN's **interaction-type wording** (e.g.
   "Drug1 may increase the anticoagulant activities of Drug2") in a prebuilt table
   (`template_severity.json`) that maps each interaction type's text → the severity
   **DDInter assigns to that *kind* of interaction in general**.
3. If neither works → **"Unknown"**.

**Model vs template — the key difference:**
- **Model** = "how severe is *this specific pair*?" (uses the drugs themselves).
- **Template** = "how severe is *this type* of interaction usually?" (same answer
  for any pair with that wording). A reasonable approximation when the model can't
  run on these drugs.

**"DDInter-derived"** = the template's severity values come from DDInter's own
ratings, grouped by interaction wording to get a typical level per type. Matching
is **direction-free** (`_norm` strips `#Drug1`/`#Drug2`), so "A increases B's
activity" and "B increases A's activity" map to the same template entry.

The API's `source` field tells you which layer answered — useful to know whether a
severity is pair-specific (model) or a type-level approximation (template).

---

## 6. Results (graphs we obtained)

The severity model was compared against four baselines — **GraphSAGE, Random
Forest, Decision Tree, MLP** — and **XGBoost won**. Headline test-set metrics:

| Metric | Value |
|--------|-------|
| Accuracy | **0.920** |
| Balanced accuracy | 0.838 |
| Macro precision | 0.866 |
| Macro recall | 0.838 |
| **Macro F1** | **0.851** |

Per-class (test set, 7,588 pairs):

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| Major | 0.88 | 0.88 | 0.88 | 1,878 |
| Minor | 0.78 | 0.69 | **0.73** | 315 |
| Moderate | 0.94 | 0.95 | 0.95 | 5,395 |

![Classification report](docs/severity/results_xgboost.png)

### 6.1 Confusion matrix
![Confusion matrix](docs/severity/confusion_xgboost.png)

Reading it (rows = true class, columns = predicted):
- **Major**: 1,646 correct; 225 leaked into Moderate, only 7 into Minor — so when
  the model is wrong about a Major, it under-calls it as Moderate, rarely as Minor.
- **Moderate**: 5,119 correct — the dominant, easiest class.
- **Minor**: 217 correct out of 315; 90 lost to Moderate. **Minor is the weak
  spot** — few samples, and it blurs with Moderate.
- The dangerous direction (Major → Minor) is essentially nonexistent (7 cases),
  which is reassuring clinically.

### 6.2 ROC curves (one-vs-rest)
![ROC curves](docs/severity/roc_xgboost.png)

All three classes separate well above chance:
- Major **AUC 0.976**, Minor **0.974**, Moderate **0.965**.
- Even Minor, the hardest class by F1, has a high AUC — the ranking is good; it's
  the Moderate/Minor **decision threshold** that costs it recall.

### 6.3 Training & validation loss
![Loss curves](docs/severity/xgboost_smooth_loss.png)

- Both training (blue) and validation (orange) `mlogloss` fall steeply, then
  flatten.
- Validation loss plateaus around **~0.24** and stops improving while training
  loss keeps dropping toward ~0.03 — the normal signal that **early stopping**
  should (and did) cut training off, taking the model at its best validation
  iteration rather than letting it overfit.

---

## 7. How to re-train / update

1. Open `backend/notebooks/xgboost-ddinter.ipynb` (Kaggle GPU recommended).
2. Point `DRUG_CSV_PATH` / `INTERACTION_CSV_PATH` at the DDInter CSVs.
3. Run all cells → it writes `ddi_severity_xgboost.json` and regenerates
   `chem_dict.pkl`, `txgnn_dict.pkl`, `drugname_to_ids.pkl`.
4. Copy all four files into `backend/models/`.
5. If the label order changes, **update `CLASSES` in `severity.py`** to match the
   new `LabelEncoder` ordering.
6. Restart the backend; confirm `severity_model_loaded: true` at `/api/health`.

> Note: `backend/models/` is **git-ignored** (large binaries), so these files are
> shipped out-of-band, not through the repo.

---

## 8. Known limitations

- **Minor-class recall (0.69)** is the weakest number — only 315 test samples and
  it overlaps Moderate. Treat a "Minor" prediction with least confidence.
- **Name-based matching** means any drug DDInter doesn't cover returns "Unknown";
  coverage is bounded by DDInter, not by the app's 1,744-drug catalog.
- The 21 tabular PK/PD features are **NaN at inference**, so at serving time the
  model relies entirely on the ChemBERTa + TxGNN embeddings.
- "Unknown" ≠ "safe" — it only means the model couldn't score the pair.

---

## 9. Label-leakage check & train/serve feature mismatch

We audited the training notebook (`notebooks/xgboost-ddinter.ipynb`) for **label
leakage** — i.e. whether the target is accidentally present in the input features.

**What we checked.** The notebook one-hot encodes a column `Interaction Category`
into 7 feature dimensions (Cell 10), while the target `y` is a `LabelEncoder` of a
**different** column, `Level`, with 3 classes `['Major','Minor','Moderate']`
(Cell 20). These are two different source columns with different cardinality
(7 vs 3).

**Verdict: no material leakage.** Three independent reasons:

1. **Different columns** — feature = `Interaction Category` (7 values),
   target = `Level` (3 values). Not the same field.
2. **Feature importance refutes it** — the whole `Interaction Category` block is
   only **1.52%** of model importance (Cell 38); ChemBERTa is 30.68% and
   **TxGNN 66.51%**. A feature that leaked the target would dominate importance,
   not sit near zero.
3. **It is NaN at inference anyway** — `severity.py` fills all 21 tabular dims
   (7 category + 5 PK + 9 PD) with `np.nan`, so the *served* model never sees the
   category feature at all.

**Caveat (honest):** we could not 100% prove the 7 categories are not a
deterministic coarsening of `Level`, because the DDInter CSVs are not in the repo
(they live on Kaggle). But if they were a target proxy, the 1.52% importance would
instead be very high — so the evidence actively argues against leakage. To close
the gap fully, run on the CSV:
```python
import pandas as pd
df = pd.read_csv("ddinteractions_details.csv")
print(df.columns.tolist())
for c in df.columns:
    if "categor" in c.lower() or "level" in c.lower():
        print(c, df[c].value_counts().to_dict())
```

**The real takeaway — train/serve mismatch.** Because the 21 tabular features are
present during **training** but **NaN during serving**, the reported **92%**
accuracy was obtained with slightly more information than the deployed model has.
Deployed severity rests entirely on the ChemBERTa + TxGNN embeddings, so real-world
accuracy is expected to be **at or a little below** the reported number, not above
it. This is a feature mismatch to document, not a correctness bug.
