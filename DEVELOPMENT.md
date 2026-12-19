# MediSafe developer setup

## Project layout

```text
MediSafe/
├── backend/
│   ├── data/        # graph, splits, NLEM maps, relation_names.json (tracked)
│   ├── pytorch/     # KnowDDI model code (tracked)
│   └── models/      # all model files tracked, including the 67 MB checkpoint
│       ├── best_graph_classifier.pth   (tracked)
│       ├── ddi_severity_xgboost.json (tracked)
│       ├── chem_dict.pkl, txgnn_dict.pkl, drugname_to_ids.pkl (preserved mappings)
│       ├── chem_name_embeddings.pkl, txgnn_name_embeddings.pkl (name-keyed fallback)
│       └── predictions.npz   # optional, only for check_predictor.py
└── frontend/
```

The backend is self-contained: all paths are relative to `backend/`. Override
individual files with `MEDISAFE_MODEL`, `MEDISAFE_RELATIONS` or
`MEDISAFE_SEVERITY_DIR`.

## Python

Use the existing Python 3.12.3 environment. Do not recreate it with a different
Python version.

From `MediSafe/backend`:

```bash
.venv/bin/python --version
.venv/bin/pip install -r requirements.txt
```

For a new machine whose Python is already 3.12.x:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Adding the interaction checkpoint

1. The checkpoint ships in the repo. To replace it, obtain the new `best_graph_classifier.pth` from the model owner.
2. Put it at `backend/models/best_graph_classifier.pth`.
3. The severity files in `backend/models/` come with the repo; without them
   severity is reported as Unknown.
4. `backend/data/relation_names.json` is the verified map from model relation IDs
   0-85 to interaction descriptions; do not use the wrong `id2rel.txt`.
5. Restart the backend in full mode.

An alternative checkpoint path can be provided with `MEDISAFE_MODEL`. The API
does not accept PyTorch state dictionaries; this checkpoint must be the complete
saved KnowDDI model produced by the existing training pipeline.

## Severity name matching

The interaction graph uses DrugBank node IDs, while the severity embedding
artifacts use drug names. `backend/severity.py` bridges them using the
catalogue's DrugBank name, NLEM name and synonyms, plus reviewed aliases. It normalizes case,
accents, Greek-letter spelling and punctuation; known terminal route tags such
as `(topical)` and `(ophthalmic)` can match the same base ingredient. It does
not automatically remove salt names or use fuzzy matches, since those can
silently map a different medicine.

Previously usable DDInter-ID mappings are checked first and preserve their exact
embeddings. For other drugs, the supplied name-keyed TxGNN table contains 7,957
embeddings, while the ChemBERTa table contains 1,620. TxGNN is required for
severity inference; when a drug lacks ChemBERTa, its ChemBERTa feature block is
NaN and the API reports the method as `txgnn_only`. With the current artifacts,
1,721/1,744 graph drugs
(98.7%) and 295/297 in-graph NLEM drugs (99.3%) have TxGNN coverage. Unmatched
drugs remain `Unknown`. No model is retrained and no embeddings are generated.

To regenerate the mapping audit after changing the catalogue, aliases or model
artifacts, run from `backend/`:

```bash
.venv/bin/python audit_severity_mapping.py
```

This writes `data/severity_drug_mapping.json`, recording each graph drug's
status, matched embedding names, ChemBERTa availability, matching rule and
whether the rule is manually curated or automatic. It does not change model
weights or runtime predictions.

## Start the backend

Full model mode, from `MediSafe/backend`:

```bash
.venv/bin/uvicorn main:app --host 0.0.0.0 --port 8000
```

Full mode was verified with the supplied checkpoint (torch 2.2.1 and dgl 2.1.0
from `requirements.txt`): model load ~6 s; 10 pairs scored in ~3.8 s. If the
checkpoint is missing, start severity-only mode:

```bash
MEDISAFE_SEVERITY_ONLY=1 .venv/bin/uvicorn main:app --host 0.0.0.0 --port 8000
```

If a local `.env` file is needed, copy `backend/.env.example` and pass it to
Uvicorn:

```bash
.venv/bin/uvicorn main:app --host 0.0.0.0 --port 8000 --env-file .env
```

Empty path variables in `.env` should be removed or filled with an absolute
path; do not leave an empty override for a setting that has a default.

## Start the frontend

From `MediSafe/frontend`:

```bash
npm install
npm run dev
```

Vite normally opens on port 5173 and proxies `/api` to
`http://localhost:8000`. If a port is occupied, Vite selects another port. The
backend CORS defaults include ports 5173 through 5175; add other local origins
with `MEDISAFE_CORS_ORIGINS`.

To use a different backend target, copy `.env.example` to `.env` and set
`VITE_DEV_API_TARGET`. For a separately hosted production API, set
`VITE_API_BASE_URL` before building.

```bash
npm run build
```

## Health and model checks

```bash
curl http://localhost:8000/api/health
```

Full mode should report:

```json
{
  "interaction_model_loaded": true,
  "severity_model_loaded": true,
  "mode": "full"
}
```

Optional predictor validation, from `MediSafe/backend`:

```bash
.venv/bin/python check_predictor.py 30
.venv/bin/python -m unittest discover -p 'test_*.py'
```

The predictor check also requires the model's `predictions.npz` reference file
and compares the web inference path with the training-time result.

## Interaction content

The KnowDDI checkpoint predicts one of 86 interaction-type templates. MediSafe
fills that template with the selected medicine names and displays it with model
confidence. DDInter 2.0 was checked as a UI/data reference: for a known pair it
shows severity plus pair-specific **Interaction** and **Management** text.

The checkpoint cannot generate DDInter's pair-specific management paragraphs.
Do not scrape DDInter pages from the application. If that data is required,
obtain an approved dataset/API with its usage terms, validate drug identifiers,
and map it separately from the model prediction.

Model predictions and severity estimates are research information, not a
clinical determination. A missing interaction prediction or an `Unknown`
severity never means that a combination is safe.

## Remaining work

- Validate TxGNN-only severity against held-out, labelled DDInter pairs, reporting
  per-class precision, recall and F1 separately from the full-embedding path.
  Embedding coverage and successful inference do not establish prediction
  accuracy; the existing full-feature metrics must not be attributed to this
  fallback without evaluation.
- Verify KnowDDI inference against the exact served checkpoint's
  `predictions.npz`, with the matching test split and relation map. Measure
  class agreement and probability differences; investigate neighbour-sampling
  differences rather than assuming exact reproduction.
- Calibrate the interaction confidence threshold (currently `0.5`) on validation
  data and review below-threshold wording. KnowDDI has no dedicated
  no-interaction class, so low confidence cannot establish that a pair is safe.
- Audit the template-severity fallback: verify drug-identity joins, count unique
  pairs rather than duplicate edges, review conflicting severities and ties,
  and measure support and majority share. Sparse or mixed evidence must not be
  presented as a confident pair-specific severity.
- Resolve the remaining TxGNN embedding gaps: 23 of the 1,744 graph drugs lack
  usable matches, including two in-graph NLEM medicines, Benzathine
  benzylpenicillin and Sodium Nitrite. Obtain verified matching embeddings or
  review confirmed identity mappings; do not substitute similar drugs. Until
  resolved, pair-specific model severity is unavailable for pairs containing
  these drugs; the existing template fallback may apply, otherwise severity
  remains `Unknown`.
- Record the exact ChemBERTa checkpoint and embedding-generation preprocessing
  with the severity teammate before generating any new embeddings. Do not mix
  vectors from a different model or pipeline into the existing feature space.
- Add focused end-to-end UI checks for medicine selection, result rendering,
  full-model and fallback paths, `Unknown` results, API failures and retries;
  verify the mobile layout and keyboard accessibility.
- Arrange pharmacist or clinician review of representative predictions and
  uncertainty wording, including incorrect predictions, missing data and
  template-based results. The application is not clinically validated.
