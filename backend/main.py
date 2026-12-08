"""
MediSafe Nepal — FastAPI backend.

    cd backend
    uvicorn main:app --port 8000

Endpoints
  GET  /api/health                  model status
  GET  /api/drugs?q=para&limit=20   search drugs (NLEM drugs first)
  POST /api/check  {"node_ids": [..]}   check every pair, ranked
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import config
from catalog import DrugCatalog
from checker import InteractionChecker
from predictor import DDIPredictor
from severity import SeverityModel

state = {}


@asynccontextmanager
async def lifespan(app):
    catalog = DrugCatalog()
    predictor = DDIPredictor(config.MODEL_PATH)
    state["catalog"] = catalog
    state["checker"] = InteractionChecker(predictor, catalog, SeverityModel())
    yield
    state.clear()


app = FastAPI(title="MediSafe Nepal API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"], allow_headers=["*"])


class CheckRequest(BaseModel):
    node_ids: list[int]


@app.get("/api/health")
def health():
    return {"status": "ok", "drugs": len(state["catalog"].drugs),
            "model": config.MODEL_PATH,
            "severity_model_loaded": state["checker"].severity.loaded}


@app.get("/api/drugs")
def drugs(q: str = Query("", max_length=100), limit: int = Query(20, ge=1, le=100)):
    return state["catalog"].search(q, limit)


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
