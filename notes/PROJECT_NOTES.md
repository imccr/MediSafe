# MediSafe Nepal — Project Notes & Work Log

> A detailed record of **what this project is**, **what state it is in now**, and
> **everything that was done in this working session** (and exactly how). Written
> so that you — or a teammate — can pick the project up cold and understand it
> without reading the whole git history.
>
> Last updated: **2026-12-18**. Branch: **`dev/shishir`**.

---

## 1. What this project is

**MediSafe Nepal** is the **interface / demo deliverable** for the *KnowDDI
Nepal* project (Mid-Term Checkpoint C). It is a small web app that screens a
patient's medicine list for **drug–drug interactions (DDIs)**.

### The idea
A pharmacist or doctor types in 2–8 medicines. The app:

1. Forms **every pair** of those medicines (3 drugs → 3 pairs, 8 drugs → 28 pairs).
2. For each pair, a trained **Graph Neural Network (KnowDDI)** predicts which of
   **86 interaction types** is most likely, with a confidence score.
3. A separate **XGBoost severity model** labels the pair **Major / Moderate /
   Minor** (clinical severity, from DDInter data).
4. It also checks whether the pair is **already known in DrugBank**.
5. Results are shown ranked, most dangerous first.

### Two models, two jobs
| Model | Type | Answers | Trained in |
|-------|------|---------|-----------|
| **KnowDDI** | Graph Neural Network (GNN) | *What kind* of interaction (1 of 86 types) + confidence | sibling repo `knowddi-kg-builder`, on Kaggle (`nepal_run_c` = **Checkpoint C**) |
| **Severity (XGBoost)** | Gradient-boosted trees | *How serious* (Major/Moderate/Minor) | `backend/notebooks/xgboost-ddinter.ipynb`, on DDInter severity labels |

The two are independent: the GNN says *what* happens, XGBoost says *how bad* it is.

### Coverage
- **1,744 drugs** total (from DrugBank), including **320 of 324** drugs on
  **Nepal's NLEM 2021** essential-medicines list (flagged in the UI).
- NLEM drugs are ranked first in search and flagged with an "NLEM" badge.

### This is decision support only
Every prediction can be wrong. *"No interaction predicted"* is **not** the same
as *"safe."* The UI carries this disclaimer; it must stay.

---

## 2. Architecture

```
MediSafe-Nepal/
├── backend/        FastAPI (Python) — serves both models over a REST API
│   ├── main.py            API: /api/health, /api/drugs, /api/drugs/nlem, /api/check
│   ├── config.py          all file paths + settings  ← EDITED THIS SESSION
│   ├── predictor.py       DDIPredictor: loads the GNN .pth, scores drug pairs
│   ├── catalog.py         drug name → DrugBank id → graph node id; search
│   ├── checker.py         builds all pairs, ranks, known-in-DrugBank lookup
│   ├── severity.py        XGBoost severity model wrapper (Major/Moderate/Minor)
│   ├── models/            ← THE MODEL FILES LIVE HERE NOW (moved this session)
│   ├── data/              ← THE DATA FILES LIVE HERE NOW (moved this session)
│   ├── pytorch/           ← GNN model CLASS CODE (needed to load the .pth)
│   └── .venv/             Python env: torch 2.2.1 CPU + dgl 2.1.0 + xgboost 3.4.1
│
└── frontend/       React + Vite — the UI
    ├── src/App.jsx, src/api.js, src/components/*, src/index.css
    └── dev server proxies /api → http://localhost:8000
```

### How a request flows
```
Browser (React, :5173)
   │  GET /api/drugs?q=warfarin        ← user types in the search box
   ▼
Vite dev-proxy  →  FastAPI (:8000)
   │
   ├─ catalog.py     finds matching drugs (DrugBank + NLEM names + synonyms)
   │
   │  POST /api/check {node_ids:[...]} ← user clicks "Check"
   ▼
checker.py → for each pair:
   ├─ predictor.py (KnowDDI GNN)  → interaction type + confidence
   ├─ severity.py  (XGBoost)      → Major / Moderate / Minor
   └─ known-in-DrugBank lookup    → from train/valid/test split files
   ▼
JSON back to the browser → ranked result cards
```

### `/api/check` response (per pair)
- `drug_a`, `drug_b` — `{name, drugbank_id, node_id, nlem}`
- `significant` — bool (confidence ≥ threshold)
- `prediction` — `{rel_id, description, confidence}`
- `alternatives` — top runner-up interaction types
- `known` — the DrugBank interaction if already recorded, else null
- `severity` — `{level, prob}` — now a real Major/Moderate/Minor, not "Unknown"

---

## 3. The two models in detail

### 3.1 KnowDDI GNN (the interaction-type model)
- File: **`backend/models/best_graph_classifier.pth`** (~65 MB).
- It is a **whole-object pickle** — i.e. the *entire* model object is saved, not
  just weights. To load it, Python must be able to `import` the original model
  **class code**, which is why `backend/pytorch/` (copied from the KG repo) must
  sit beside it. `predictor.py` does `sys.path.insert(0, PYTORCH_DIR)` so the
  unpickler can find those classes.
- The graph the model reasons over is stored **inside** the `.pth`; the predictor
  rebuilds it on load. It scores a pair in **both directions** and keeps the more
  confident one.
- This session's deployed checkpoint is **Checkpoint C** (`nepal_run_c`), the
  retrained Kaggle model, copied from `knowddi-kg-builder/results_checkpointC/`.
- Trained with torch 2.4 / dgl 2.4 on Kaggle; **loads fine here on torch 2.2.1**
  (verified — backend starts and `interaction_model_loaded: true`).

### 3.2 XGBoost severity model
- File: **`backend/models/ddi_severity_xgboost.json`** (~22 MB) + 3 companions.
- Wrapper: `backend/severity.py`. It loads the XGBoost model plus three pickled
  lookup tables and builds a **1,813-dimensional feature vector** per pair:
  - `N_TABULAR = 7 + 5 + 9 = 21` tabular features (filled NaN at inference)
  - `chem_dict.pkl` → **384-dim** chemical embedding per drug (×2 drugs)
  - `txgnn_dict.pkl` → **512-dim** TxGNN embedding per drug (×2 drugs)
  - → `21 + 2·384 + 2·512 = 1813`
  - `drugname_to_ids.pkl` maps drug names → the DDInter IDs used to look up those
    embeddings.
- Output classes: **Major / Moderate / Minor** (plus "Unknown" only as a fallback
  when a drug has no embedding).
- **Benchmark (from `ddinter_results-.zip`)** — XGBoost was the best of 5 models
  tried (also: GraphSAGE, Random Forest, Decision Tree, MLP):

  | Metric | Value |
  |--------|-------|
  | Accuracy | **0.920** |
  | Balanced accuracy | 0.838 |
  | Macro F1 | **0.851** |
  | Major (F1) | 0.88 (support 1,878) |
  | Moderate (F1) | 0.95 (support 5,395) |
  | Minor (F1) | 0.73 (support 315 — weakest, few samples) |
  | Test pairs | 7,588 |

- The four required files all sit in `backend/models/`; if **any** is missing, or
  if the `xgboost` package isn't installed, severity silently falls back to
  "Unknown" (it never blocks the app).

---

## 4. What was done in THIS session (chronological)

### 4.1 Frontend restyle (later discarded)
- Restyled the React UI to match two design mockups
  (`1 · Check medicines-html.zip`, `2 · Results + Why-html.zip`) — IBM Plex Sans,
  brand teal `#0B5F7A`, two-column layout with a "Why this prediction" panel.
- This was committed, **but later thrown away** (see 4.4) because a teammate had
  already pushed their *own* redesign to `main`. The current frontend is the
  teammate's version from `main`, not this restyle.

### 4.2 `.gitignore` additions
Added so junk/large/private files never get committed:
```
*.zip        # the design-mockup zips and ddinter_results zip
CLAUDE.md    # Claude's private project-instructions file
```
(`*.pth`, `.venv/`, `node_modules/`, `dist/` were already ignored.)

### 4.3 Renamed the OLD GNN model (to avoid confusion)
The old August model in the sibling repo was renamed so the new Kaggle model
could take the canonical name without clobbering it:
```
knowddi-kg-builder/results/best_graph_classifier.pth
   → best_graph_classifier_OLD_aug22.pth
```
*(Historical note — see 4.6, the model now lives inside this repo instead.)*

### 4.4 Pulled teammate's `main`, hit a conflict, then reset to `main`
- A teammate pushed to `main` (frontend redesign + severity integration + a
  model-handoff doc). Pulling into `dev/shishir` gave a **merge conflict in
  `backend/config.py`** (their KG-root paths vs. a self-contained `assets/`
  layout) plus a data-format change (`id2rel.txt` CSV → `relation_names.json`).
- **Decision:** discard local branch changes and take `main` wholesale.
  ```
  git merge --abort
  git reset --hard origin/main      # branch now == main (commit fd066e1)
  rm -rf backend/assets             # removed a leftover untracked folder
  ```
- So the **baseline is now the teammate's `main`**: the current frontend and the
  `config.py` that reads `RELATION_NAMES` come from them.

### 4.5 Installed `xgboost` into the backend venv
The severity model files were present but the package wasn't:
```
backend/.venv/bin/pip install xgboost        # → xgboost 3.4.1
```
After this, `severity_model_loaded: true`.

### 4.6 Made the backend **self-contained** (models + data moved into the repo)
Previously the backend read the model, code and data from the **sibling repo**
`../knowddi-kg-builder`. We moved everything it needs into `backend/` so the app
runs on its own. Files copied:

| Into the repo | From the sibling repo | Why needed |
|---------------|----------------------|------------|
| `backend/pytorch/` | `pytorch/` | model **class code** to unpickle the `.pth` |
| `backend/models/best_graph_classifier.pth` | `results_checkpointC/best_graph_classifier.pth` | the GNN (Checkpoint C) |
| `backend/data/relation_names.json` | `results_checkpointB/graphs/relation_names.json` | maps rel-id → interaction text |
| `backend/data/node2id.json` | `raw_data/Drugbank/node2id.json` | drug → graph node id |
| `backend/data/drugbank_drugs.csv` | `drugbank_drugs.csv` | drug catalog |
| `backend/data/MAPPED_286.json`, `APPENDED_34.json` | repo root | NLEM flags |
| `backend/data/splits/{train,valid,test}.txt` | `data/drugbank/*` | known-DrugBank-pair lookup |

> **Why `relation_names.json` came from checkpoint B, not C:** Checkpoint C's
> folder only ships training plots, no `relation_names.json`. The relation-id →
> text mapping is **fixed by the dataset** (same 86 relations regardless of which
> checkpoint trained the weights), so checkpoint B's copy is correct to reuse.

Then **`backend/config.py` was repointed** from `KG_ROOT/...` paths to local
`BACKEND_DIR/...` paths (`PYTORCH_DIR`, `MODEL_PATH`, `RELATION_NAMES`,
`NODE2ID`, `DRUGS_CSV`, `NLEM_FILES`, `KNOWN_DDI_FILES`). `config.py` is the
**only tracked file changed** in the current working tree.

### 4.7 Verified both models load
```
GET /api/health →
{ "status":"ok", "drugs":1744, "mode":"full",
  "interaction_model_loaded": true,
  "severity_model_loaded": true,
  "model": ".../backend/models/best_graph_classifier.pth" }
```
Drug search (`/api/drugs?q=warfarin`) returns real results. The sibling repo is
**no longer required at runtime.**

### 4.8 Checked the severity model against the benchmark zip
`ddinter_results-.zip` (the 5-model comparison) was extracted and inspected. Its
`xgboost/xgboost_model (1).json` is **byte-for-byte identical** (same md5) to the
already-deployed `backend/models/ddi_severity_xgboost.json` — so nothing needed
re-copying. The zip is otherwise just evaluation plots and can be deleted.

---

## 5. Current state (as of this writing)

- **Branch:** `dev/shishir`, based on `main` commit `fd066e1`.
- **Uncommitted changes:**
  - `M backend/config.py` — repointed to local paths
  - `?? backend/data/` — the moved data files (untracked)
  - `?? backend/pytorch/` — the moved model class code (untracked)
  - `backend/models/*` — model files present on disk (`.pth` is gitignored;
    the `.json`/`.pkl` severity files are **not** gitignored yet)
- **Both models load; the backend runs fully self-contained.**

### Model/data file sizes (for deciding what to commit vs. ignore)
```
backend/models/best_graph_classifier.pth   65 MB   (gitignored via *.pth)
backend/models/ddi_severity_xgboost.json   22 MB   (NOT ignored)
backend/models/chem_dict.pkl              2.5 MB   (NOT ignored)
backend/models/txgnn_dict.pkl             3.2 MB   (NOT ignored)
backend/models/drugname_to_ids.pkl         52 KB   (NOT ignored)
backend/data/  (relation_names, node2id, drugs csv, NLEM, splits)  ~3.4 MB total
```

---

## 6. How to run it

```bash
# backend  (loads both models in ~10 s, ~0.8 GB RAM, ~0.5 s per pair on CPU)
cd backend
source .venv/bin/activate          # venv already has torch 2.2.1 CPU, dgl, xgboost
uvicorn main:app --port 8000       # must be port 8000 — the frontend proxy expects it

# frontend  (separate terminal)
cd frontend
npm run dev                        # http://localhost:5173
```

Useful env toggles (see `backend/config.py` / `.env.example`):
- `MEDISAFE_SEVERITY_ONLY=1` — run without the GNN (severity only), e.g. for UI work.
- `MEDISAFE_THRESHOLD` — confidence cut-off for "significant" (default 0.5, a
  **placeholder** still to be tuned on the validation set).
- `MEDISAFE_MODEL`, `MEDISAFE_RELATIONS` — override model / relation-map paths.

---

## 7. Open items / what's left

1. **Decide what to commit.** The big `.json`/`.pkl` model files are not
   gitignored — either add `backend/models/*.json`, `backend/models/*.pkl` to
   `.gitignore` (and ship models another way), or commit them (repo grows ~28 MB,
   not counting the already-ignored 65 MB `.pth`).
2. **Tune `CONFIDENCE_THRESHOLD`** on the validation set (currently a 0.5
   placeholder).
3. **Minor-class severity** is the weak spot (F1 0.73, only 315 samples) — note it
   when reporting results.
4. **The `*.zip` design mockups and `ddinter_results-.zip`** are gitignored and
   safe to delete locally once you've kept any plots you want for a report.
5. **Housekeeping in the sibling repo:** the old GNN was renamed to
   `best_graph_classifier_OLD_aug22.pth`; the sibling repo is no longer used at
   runtime but still holds training code and raw data.

---

## 8. Key facts to remember

- **Two models, two questions:** KnowDDI GNN = *what interaction*; XGBoost =
  *how severe*. They are independent.
- **How the interaction type is chosen vs. the 0.5 threshold** (common confusion):
  the GNN outputs **86 probabilities that sum to 1**; the predicted type is simply
  the **highest one (argmax)** — *not* "whichever is > 0.5" (with 86 classes the
  winner is often below 0.5). `CONFIDENCE_THRESHOLD = 0.5` is a **separate
  confidence gate**: if the top probability **≥ 0.5** the pair is flagged
  **"significant"** (trust it, show severity); if **< 0.5** it's shown as "no
  significant interaction" and severity is skipped. The 0.5 is an **untuned
  placeholder** — still on the open-items list to tune on the validation set.
- The GNN `.pth` is a **whole-object pickle** → it **cannot load without
  `backend/pytorch/`** (the class code) on the path.
- `relation_names.json` is **dataset-fixed**, so it's safe across checkpoints.
- Severity needs **4 files** in `backend/models/` **and** the `xgboost` package,
  or it falls back to "Unknown" (never an error).
- The backend **must** run on **port 8000** (the Vite proxy is hard-wired to it).
- **Never commit/push** was a standing project rule — commits were always left to
  the human; this doc records commands, it doesn't run them.

---

## Handling class imbalance (severity model)

The severity dataset is heavily skewed: **Moderate 5,395 / Major 1,878 /
Minor 315** (~17 : 6 : 1). Left unhandled, the model learns Moderate well and
neglects Major and especially Minor. How we handle / can handle it:

### In the dataset (data-level)
- **SMOTE — Synthetic Minority Over-sampling Technique.** Instead of just copying
  rare rows, SMOTE *creates new synthetic* Minor/Major samples by interpolating
  between existing ones (pick a real minority point, find a near neighbour of the
  same class, and make a new point on the line between them). It works directly on
  our numeric embedding vectors. **Apply to the TRAINING set only** — never the
  test set, or the score is inflated. Variants `SMOTETomek` / `SMOTEENN` also clean
  overlapping points.
- **Undersampling** the majority (drop some Moderate rows) — simpler but throws
  away real data; usually a last resort.
- **Combine**: mild Moderate undersample + SMOTE on Minor.

### In training (algorithm-level) — *already done*
- **Balanced sample weights** (`compute_sample_weight(class_weight="balanced")`)
  make a rare-class mistake cost proportionally more, so the loss isn't dominated
  by Moderate.
- **`mlogloss` + early stopping** guides training on calibrated multi-class
  probability (all classes count), not majority-class accuracy, and stops at the
  best validation point.
- **Stratified splits** (`stratify=y`) keep each class's proportion in
  train/val/test, so Minor is never missing from the test set.

### In evaluation
- Do **not** trust plain accuracy (predicting all-Moderate alone ≈ 71%).
- Report **balanced accuracy**, **macro-F1**, and the **per-class confusion
  matrix** — these weight all three classes equally and exposed the real weak
  spot: **Minor recall 0.69**.

### Clinical priority
This is a safety tool, so the costliest error is **missing a Major** interaction.
Beyond balancing, we can **lower the decision threshold for Major** (favour recall)
and judge the model mainly on **Major recall**, not overall accuracy.

### Recommended next step
Balanced weights are in place. The highest-value addition is **SMOTE on the train
split**, then re-measure macro-F1 and especially **Minor / Major recall** to see if
they improve.

## Why the GNN macro-F1 jitters epoch to epoch (rare classes)

Macro-F1 weights every class **equally**, regardless of size. A class with only
1–2 test samples can only score F1 = 0 or 1: predict its single sample right →
1.0, miss it → 0.0, nothing in between. As the model's weights shift slightly
each epoch, that one sample **flips** right↔wrong, swinging the whole macro-average
— even though the model didn't really get better or worse. Big classes (e.g. type
48 ≈ 12K samples) stay steady, so the jitter is purely these rare classes.
Accuracy / micro-F1 weight by sample count, so they barely move.

Out of **38,528** test pairs across **86** classes, **16 classes have ≤5 test
samples**. The rarest:

| Type | Test samples | Interaction |
|------|--------------|-------------|
| 25 | 1 | may decrease antiplatelet activity |
| 41 | 1 | risk of hyperkalemia increased |
| 0  | 2 | increase photosensitizing activity |
| 27 | 2 | increase dermatologic adverse effects |
| 30 | 2 | risk of hypertension |
| 40 | 2 | increase hypotensive / CNS effects |
| 42 | 2 | protein binding decreased |
| 43 | 2 | increase central neurotoxic activity |
| 51 | 2 | decrease analgesic activity |
| 61 | 2 | bioavailability increased |
| 6  | 4 | increase ototoxic activity |
| 45 | 5 | increase bronchoconstrictory activity |

**Defense takeaway:** quote accuracy / micro-F1 (0.9375) and macro-F1 (0.92)
*together*; the epoch-to-epoch macro-F1 wobble is noise from these tiny classes,
not instability of the model.

## How the severity model (XGBoost) works — algorithm

XGBoost = **eXtreme Gradient Boosting**: it combines many **weak learners**
(shallow decision trees, `max_depth = 5`) into one strong model. A single depth-5
tree is only slightly better than guessing; hundreds of them, each fixing the
previous ones' mistakes, make a strong classifier.

### Training (the boosting loop)
1. **Baseline** — start every sample at the overall class frequencies
   (Moderate ≈ 71%, Major ≈ 25%, Minor ≈ 4%), stored as log-odds (`base_score`).
   Balanced sample weights nudge this so the rare classes aren't buried.
2. **Residuals** — for each sample compute how wrong the current prediction is:
   `residual = (true − predicted prob)`. These are the gradients of log-loss
   (XGBoost also uses the 2nd derivative, the hessian). Big residual = badly
   predicted sample (often a rare-class pair) → "push this one harder."
3. **Fit one shallow tree (depth 5)** to those residuals: it scans the 1,813
   features (ChemBERTa + TxGNN) for splits that group similar-residual samples,
   up to 32 leaves. Each leaf's value = the correction for samples landing there.
   The tree naturally focuses its splits on the big residuals.
4. **Add the tree**, scaled by the learning rate (0.05 = *shrinkage*):
   `new pred = old pred + 0.05 × leaf correction`. Small steps avoid overshoot /
   overfitting — which is why many trees are needed.
5. **Repeat** 2–4: each new tree targets the *remaining* (smaller) errors. Trees
   are built **sequentially** — tree #500 exists only to fix what #1–499 missed.
6. **Stop** at early stopping (validation log-loss stops improving) or at the
   10,000-tree cap. In practice early stopping keeps far fewer than 10,000.
7. **Predict** — sum all trees → softmax → 3 class probabilities → highest wins.

### Rounds and tree count
- A **round** = one boosting iteration = one `n_estimators` step.
- For 3 classes, **1 round = 3 trees** (one each for Major / Minor / Moderate).
  So 500 rounds → 1,500 trees. `n_estimators = 10000` is the *max* rounds; early
  stopping cuts it short.

### Inference (for a drug-A / drug-B pair)
1. Build the pair's 1,813-dim feature vector (ChemBERTa + TxGNN of both drugs).
2. Run it through **all the Major trees** → sum → Major score; same for Minor and
   Moderate trees. Each tree is a **single top-to-bottom walk** (5 decisions → one
   leaf), traversed **once** — no looping inside a tree.
3. 3 raw scores → **softmax** → 3 probabilities that sum to 1.
4. **Highest wins** → severity label + its confidence.

One trained forward pass is fast (~instant) even with hundreds of trees: the
iterative part is only *training*; inference just walks each stored tree once.

### Hyperparameters
`n_estimators = 10000` (max, early-stopped), `max_depth = 5`, learning rate
`0.05`, balanced sample weights, `mlogloss` eval metric, early-stopping rounds 40.
