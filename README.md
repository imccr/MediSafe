# MediSafe Nepal

Drug–drug interaction screening for Nepal. Pick two or more medicines; every
pair is checked by a graph neural network (KnowDDI) trained on DrugBank plus
Nepal's NLEM 2021 essential medicines, and the results are ranked by severity.

| Part | Stack | Folder |
|---|---|---|
| Frontend | React + Vite | `frontend/` |
| Backend | FastAPI + PyTorch/DGL (CPU) | `backend/` |
| Model + data | KnowDDI | `../knowddi-kg-builder` (read by path) |

## Run

Backend (port 8000):

    cd backend
    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
    .venv/bin/uvicorn main:app --port 8000

Frontend (port 5173, forwards `/api` to the backend):

    cd frontend
    npm install
    npm run dev

Open http://localhost:5173.

The backend expects `knowddi-kg-builder` next to this repo. Point elsewhere with
`MEDISAFE_KG_ROOT`; use another model file with `MEDISAFE_MODEL`.

## How a pair is checked

1. Drug name → DrugBank ID → node ID (`backend/catalog.py`).
2. 2-hop subgraph around the pair, same settings as training (hop 2, 50 nodes
   per hop), scored in both directions (`backend/predictor.py`).
3. Most confident of the 86 interaction types; below the confidence threshold
   the pair is reported as "no significant interaction detected".
4. Severity from the severity model (`backend/severity.py`) — currently a
   placeholder returning **Unknown**, which never means safe.

`backend/check_predictor.py` verifies the predictor against the training-time
test predictions: 98% identical answers on 300 test pairs.

## API

- `GET /api/health`
- `GET /api/drugs?q=para` — search by DrugBank name, NLEM name or synonym
- `POST /api/check` `{"node_ids": [219, 521]}` — 2 to 8 drugs

Research prototype for academic demonstration — not medical advice.
