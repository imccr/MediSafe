# MediSafe Nepal — API & Request Flow (plain-language guide)

This explains **what the backend offers** (the API) and **what happens step by
step** when the frontend asks it to check medicines. Written to be read cold.

---

## 1. The big picture

```
   React frontend  ──HTTP──▶  FastAPI backend  ──▶  GNN model + Severity model
   (browser, :5173)            (:8000)              (loaded once at startup)
```

- The **frontend** is just the screen: a search box and a results table.
- The **backend** does the thinking: it owns the two trained models and answers
  questions over HTTP.
- They talk in **JSON** over a few simple URLs ("endpoints"). In development the
  Vite dev server forwards anything starting with `/api` to `http://localhost:8000`.

Nothing in the browser touches the models directly — it only ever asks the
backend and shows what comes back.

---

## 2. The endpoints (the API surface)

All live in `backend/main.py`. There are only four.

### `GET /api/health`
"Is the backend alive and are the models loaded?"
Returns how many drugs are known, the mode (`full` or `severity_only`), and two
flags: `interaction_model_loaded`, `severity_model_loaded`. The frontend uses it
to show status; you use it to confirm both models came up.

### `GET /api/drugs?q=para&limit=20`
"Find drugs whose name matches `para`."
Returns a list of matches. **NLEM drugs rank first** (Nepal's essential-medicines
list). Each match carries the drug's `name`, `drugbank_id`, `node_id`, and an
`nlem` flag. The frontend calls this on every keystroke in the search box.

### `GET /api/drugs/nlem`
"List all the mapped NLEM drugs." Used to show the Nepal essential-medicines set.

### `POST /api/check`  — the main one
Body: `{"node_ids": [12, 48, 103]}` — the drugs the user picked, by their graph
node IDs. The backend checks **every pair** and returns a ranked list of results.
This is where both models run.

---

## 3. What happens on `POST /api/check` — step by step

Say the user picked **3 drugs**. Here is the whole journey.

### Step 0 — the frontend sends the request
`src/api.js` → `checkInteractions([12, 48, 103])` POSTs the node IDs as JSON.

### Step 1 — validate the input (`main.py`)
- Drop duplicate IDs, keep order.
- Need **at least 2** drugs → else `400 "Choose at least two different drugs."`
- At most **8** (`MAX_DRUGS`) → else `400`.
- Every ID must be a real drug → else `404 "Unknown drug node IDs"`.

### Step 2 — make all the pairs (`checker.py`)
3 drugs → 3 pairs: (12,48), (12,103), (48,103).
(8 drugs would be 28 pairs — that's why the limit is 8.)

### Step 3 — run the GNN on every pair (both directions)
The model is **directional** ("drug A acts on drug B" can differ from B on A), so
each pair is scored **both ways** in one batch. For each direction the model
returns a probability over the **86 interaction types**. The backend keeps the
**more confident direction** and calls that the head→tail order.

### Step 4 — read off the prediction
For the winning direction:
- **Top type** = the interaction with the highest probability → `prediction`
  (its `rel_id`, a human-readable `description`, and `confidence`).
- **Runners-up** = the next 2 types → `alternatives`.
- **significant?** = `confidence ≥ CONFIDENCE_THRESHOLD` (currently **0.5**,
  a placeholder). If below, the pair is shown as "no significant interaction" and
  severity is skipped.

### Step 5 — is this pair already known in DrugBank?
The backend looks the pair up in the known-DDI list. If found, it fills `known`
(and `known_matches_prediction` says whether the model agreed with the known
label). This tells the user "is this a *new* prediction or a documented fact?"

### Step 6 — get the severity (Major / Moderate / Minor)
Only for significant pairs. Severity is tried in **two layers**:
1. **The XGBoost severity model** (`severity.py` → `predict_detail`). It builds the
   drug-pair feature vector (ChemBERTa + TxGNN embeddings) and predicts a level +
   probability. `source: "model"`.
2. **Template fallback** — if the model can't map these drugs (the name-bridge
   miss we documented), the backend falls back to a **DDInter-derived severity for
   that interaction type's wording**. `source: "template"`.
3. If neither works → `level: "Unknown"`.

### Step 7 — rank the results
Sort so the user sees the scariest first:
1. significant pairs before non-significant,
2. then by severity (Major → Moderate → Minor → Unknown),
3. then by confidence.

### Step 8 — send JSON back
The frontend renders each pair as a card/row. Response also carries `num_pairs`,
the `threshold` used, the two model-loaded flags, and `elapsed_s`.

---

## 4. The shape of one result (per pair)

```jsonc
{
  "drug_a": { "name": "Warfarin", "drugbank_id": "DB00682", "node_id": 12, "nlem": true },
  "drug_b": { "name": "Aspirin",  "drugbank_id": "DB00945", "node_id": 48, "nlem": true },
  "significant": true,
  "prediction": {
    "rel_id": 46,
    "description": "Aspirin may increase the anticoagulant activities of Warfarin",
    "confidence": 0.98
  },
  "alternatives": [ { "rel_id": 72, "description": "...", "confidence": 0.01 }, ... ],
  "known": { "rel_id": 46, "description": "..." },   // or null if not in DrugBank
  "known_matches_prediction": true,
  "severity": {
    "level": "Major",          // Major | Moderate | Minor | Unknown
    "probability": 0.88,        // null when it came from the template fallback
    "source": "model",          // "model" | "template"
    "method": "embedding"       // how severity was resolved
  }
}
```

---

## 5. Startup — how the models get loaded (once)

On `uvicorn main:app` start, the `lifespan` function:
1. Builds the **DrugCatalog** (names ↔ DrugBank IDs ↔ node IDs, NLEM flags).
2. Loads the **GNN** (`DDIPredictor`, ~10 s) — unless `MEDISAFE_SEVERITY_ONLY=1`,
   a preview mode that skips the GNN when its checkpoint is missing.
3. Creates the **SeverityModel** and the **InteractionChecker** that ties them
   together.
Everything is held in memory, so each `/api/check` is fast (no reloading).

---

## 6. Two running modes

| Mode | When | What works |
|------|------|------------|
| **full** | GNN checkpoint present (normal) | interaction type + confidence + severity |
| **severity_only** | `MEDISAFE_SEVERITY_ONLY=1` or no checkpoint | severity only; prediction says "interaction model not loaded" |

---

## 7. One-line summary

**The frontend picks drug node IDs → `POST /api/check` → backend pairs them up →
GNN predicts the interaction type (both directions, keep the confident one) →
checks DrugBank → XGBoost (or template) adds severity → results ranked scariest-
first → JSON back to the screen.**
