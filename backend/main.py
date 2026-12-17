"""
MediSafe Nepal — FastAPI backend.

    cd backend
    uvicorn main:app --port 8000

Endpoints
  GET  /api/health                  model status
  GET  /api/drugs?q=para&limit=20   search drugs (NLEM drugs first)
  GET  /api/drugs/nlem              list mapped NLEM drugs
  POST /api/check  {"node_ids": [..]}   check every pair, ranked
"""

from contextlib import asynccontextmanager
import os

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import config
from catalog import DrugCatalog
from checker import InteractionChecker
from severity import SeverityModel

state = {}


@asynccontextmanager
async def lifespan(app):
    catalog = DrugCatalog()
    # Opt-in preview when the GNN checkpoint is unavailable: severity only.
    if config.SEVERITY_ONLY:
        predictor = None
    else:
        if not os.path.exists(config.MODEL_PATH):
            raise RuntimeError(
                f"Interaction checkpoint not found: {config.MODEL_PATH}. "
                "Place best_graph_classifier.pth there or start with "
                "MEDISAFE_SEVERITY_ONLY=1."
            )
        from predictor import DDIPredictor  # imports torch/dgl, unneeded in severity-only mode
        predictor = DDIPredictor(config.MODEL_PATH)
    state["catalog"] = catalog
    state["checker"] = InteractionChecker(predictor, catalog, SeverityModel(catalog))
    yield
    state.clear()


app = FastAPI(title="MediSafe Nepal API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_methods=["*"], allow_headers=["*"])


class CheckRequest(BaseModel):
    node_ids: list[int]


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "drugs": len(state["catalog"].drugs),
        "mode": "severity_only" if config.SEVERITY_ONLY else "full",
        "interaction_model_loaded": state["checker"].predictor is not None,
        "severity_model_loaded": state["checker"].severity.loaded,
        "model": config.MODEL_PATH,
    }


@app.get("/api/drugs")
def drugs(q: str = Query("", max_length=100), limit: int = Query(20, ge=1, le=100)):
    return state["catalog"].search(q, limit)


@app.get("/api/drugs/nlem")
def nlem_drugs():
    return state["catalog"].nlem_drugs()


@app.post("/api/check")
def check(req: CheckRequest):
    ids = list(dict.fromkeys(req.node_ids))          # drop duplicates, keep order
    if len(ids) < 2:
        raise HTTPException(400, "Choose at least two different drugs.")
    if len(ids) > config.MAX_DRUGS:
        raise HTTPException(400, f"Choose at most {config.MAX_DRUGS} drugs.")
    unknown = [i for i in ids if state["catalog"].get(i) is None]
    if unknown:
        raise HTTPException(404, f"Unknown drug node IDs: {unknown}")
    return state["checker"].check(ids)
