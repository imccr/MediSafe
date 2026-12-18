# MediSafe developer setup

## Project layout

```text
MediSafe/
├── backend/
│   ├── data/        # graph, splits, NLEM maps, relation_names.json (tracked)
│   ├── pytorch/     # KnowDDI model code (tracked)
│   └── models/      # all model files tracked, including the 67 MB checkpoint
│       ├── best_graph_classifier.pth   (tracked)
│       ├── ddi_severity_xgboost.json, chem_dict.pkl, txgnn_dict.pkl, drugname_to_ids.pkl  (tracked)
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
