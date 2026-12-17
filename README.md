# MediSafe Nepal

Drug–drug interaction screening for Nepal. Pick two or more medicines; every
pair is checked by a graph neural network (KnowDDI) trained on DrugBank plus
Nepal's NLEM 2021 essential medicines. Results are ordered by prediction,
severity when available, and model confidence. A separate XGBoost model
provides severity estimates for supported medicine names.

| Part | Stack | Folder |
|---|---|---|
| Frontend | React + Vite | `frontend/` |
| Backend | FastAPI + PyTorch/DGL (CPU) | `backend/` |
| Model + data | KnowDDI | `../knowddi-kg-builder` (read by path) |

## Run

See [DEVELOPMENT.md](DEVELOPMENT.md) for the complete drop-in model, environment,
server, and validation procedure.

Full backend (port 8000, checkpoint required):

    cd backend
    .venv/bin/uvicorn main:app --port 8000

Frontend (normally port 5173, forwards `/api` to the backend):

    cd frontend
    npm install
    npm run dev

Open http://localhost:5173.

The backend expects `knowddi-kg-builder` next to this repo, including the
interaction checkpoint at `results/best_graph_classifier.pth` and the verified
relation map at `results/graphs/relation_names.json`. Point elsewhere with
`MEDISAFE_KG_ROOT`; use another checkpoint with `MEDISAFE_MODEL`.

The frontend navigation includes Check, session-only History, Drug list
(NLEM), and About. How it works and Data & coverage are within About. The
header theme toggle switches between light and dark themes and remembers the
choice in the browser.
The checker uses a two-column medicine-selection/pair-review workspace on
desktop and a stacked layout on mobile. IBM Plex Sans is self-hosted from
`frontend/public/fonts/`, with its SIL Open Font License included there.

## How a pair is checked

1. Drug name → DrugBank ID → node ID (`backend/catalog.py`).
2. 2-hop subgraph around the pair, same settings as training (hop 2, 50 nodes
   per hop), scored in both directions (`backend/predictor.py`).
3. Most confident of the 86 interaction types; below the confidence threshold
   the pair is not surfaced as a significant model prediction.
4. Severity from the XGBoost model (`backend/severity.py`). `Unknown` never
   means safe.

`backend/check_predictor.py` verifies the predictor against the training-time
test predictions: 98% identical answers on 300 test pairs.

## API

- `GET /api/health`
- `GET /api/drugs?q=para` — search by DrugBank name, NLEM name or synonym
- `GET /api/drugs/nlem` — list the NLEM mappings and graph availability
- `POST /api/check` `{"node_ids": [219, 521]}` — 2 to 8 drugs

The interaction model predicts a broad interaction type, not DDInter's
pair-specific narrative or management advice. Research prototype for academic
demonstration — not medical advice.

## Change logs

- [Frontend changes](frontend/CHANGELOG.md)
- [Backend changes and integration status](backend/CHANGELOG.md)
