"""
MediSafe Nepal — FastAPI REST API
====================================
Provides two endpoints:
    POST /predict/pair    — predict interaction for a single drug pair
    POST /predict/screen  — polypharmacy screening for multiple drugs

The model and mappers are loaded once at startup and shared across requests.

Run:
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
"""

import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    ScreeningRequest, ScreeningResponse,
    PairRequest, InteractionResult, DrugInfo,
    Severity,
)
from src.inference.predictor import DDIPredictor
from src.nepal.drug_mapper import DrugMapper
from src.nepal.severity_engine import SeverityEngine
from src.nepal.polypharmacy import PolypharmacyScreener

# ---------------------------------------------------------------------------
# Configuration — adjust paths to your environment
# ---------------------------------------------------------------------------
MODEL_PATH = os.getenv('MODEL_PATH', 'experiments/medisafe_drugbank/best_graph_classifier.pth')
DATA_DIR = os.getenv('DATA_DIR', 'data/drugbank')
NLEM_PATH = os.getenv('NLEM_PATH', 'data/raw/nlem_nepal_2021.json')
NODE2ID_PATH = os.getenv('NODE2ID_PATH', 'data/drugbank/node2id.json')
DEVICE = os.getenv('DEVICE', 'cpu')

# Global state populated at startup
_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    predictor = DDIPredictor(MODEL_PATH, DATA_DIR, device=DEVICE)
    mapper = DrugMapper(NLEM_PATH, NODE2ID_PATH)
    severity = SeverityEngine()
    screener = PolypharmacyScreener(predictor, mapper, severity)
    _state.update(predictor=predictor, mapper=mapper, severity=severity, screener=screener)
    yield
    _state.clear()


app = FastAPI(
    title='MediSafe Nepal API',
    description='Drug-Drug Interaction prediction and polypharmacy screening for Nepal',
    version='1.0.0',
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*'],
)


@app.get('/', tags=['health'])
def root():
    return {'status': 'ok', 'service': 'MediSafe Nepal API'}


@app.post('/predict/pair', response_model=InteractionResult, tags=['prediction'])
def predict_pair(req: PairRequest):
    """
    Predict DDI for a single pair of drug names.
    Returns severity, description, and clinical recommendation.
    """
    mapper: DrugMapper = _state['mapper']
    predictor: DDIPredictor = _state['predictor']
    severity: SeverityEngine = _state['severity']

    d1 = mapper.lookup(req.drug1)
    d2 = mapper.lookup(req.drug2)

    if d1['node_id'] is None:
        raise HTTPException(422, detail=f"Drug '{req.drug1}' not found in dataset.")
    if d2['node_id'] is None:
        raise HTTPException(422, detail=f"Drug '{req.drug2}' not found in dataset.")

    class_id, confidence = predictor.predict(d1['node_id'], d2['node_id'])

    if confidence < req.confidence_threshold:
        return InteractionResult(
            drug1=req.drug1, drug2=req.drug2,
            has_interaction=False,
            class_id=class_id, confidence=confidence,
            severity=Severity.LOW,
            description='No significant interaction detected.',
            recommendation='Continue monitoring as clinically indicated.',
            drug1_nlem=d1['in_nlem'], drug2_nlem=d2['in_nlem'],
        )

    info = severity.get_info(class_id, req.drug1, req.drug2)
    return InteractionResult(
        drug1=req.drug1, drug2=req.drug2,
        has_interaction=True,
        class_id=class_id, confidence=confidence,
        severity=Severity(info['severity'].value),
        description=info['description'],
        recommendation=info['recommendation'],
        drugbank_type_id=info['drugbank_type_id'],
        drug1_nlem=d1['in_nlem'], drug2_nlem=d2['in_nlem'],
    )


@app.post('/predict/screen', response_model=ScreeningResponse, tags=['prediction'])
def screen_polypharmacy(req: ScreeningRequest):
    """
    Screen all pairwise interactions for a list of drugs.
    Results are ranked by severity (Critical first).
    Suitable for pharmacy billing software integration.
    """
    screener: PolypharmacyScreener = _state['screener']
    screener.threshold = req.confidence_threshold
    result = screener.screen(req.drugs)

    drugs = [DrugInfo(**d) for d in result['drugs']]

    def _to_interaction(r: dict) -> InteractionResult:
        return InteractionResult(
            drug1=r['drug1'], drug2=r['drug2'],
            has_interaction=r['has_interaction'],
            class_id=r['class_id'], confidence=r['confidence'],
            severity=Severity(r['severity'].value),
            description=r['description'],
            recommendation=r['recommendation'],
            drugbank_type_id=r.get('drugbank_type_id'),
            drug1_nlem=r['drug1_nlem'], drug2_nlem=r['drug2_nlem'],
        )

    interactions = [_to_interaction(r) for r in result['interactions']]
    no_interaction = [_to_interaction(r) for r in result['no_interaction']]

    return ScreeningResponse(
        drugs=drugs,
        interactions=interactions,
        no_interaction=no_interaction,
        errors=result['errors'],
        summary=result['summary'],
    )
