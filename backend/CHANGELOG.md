# Backend changelog

## 2026-12-17

- Added `GET /api/drugs/nlem` for all 320 NLEM-to-DrugBank mappings, including entries without a node in the current graph.
- Existing integration status recorded for the next backend phase: the severity hook returns `Unknown`; the confidence threshold is still a placeholder; the configured GNN checkpoint must be present and compatible before inference can be verified.
- Renamed the supplied XGBoost severity artifact to `models/ddi_severity_xgboost.json`; confirmed classes 0/1/2 map to Major/Moderate/Minor. Prediction integration is pending the exact 1,813-feature training pipeline.

## 2026-12-17 (severity integration)

- Implemented `SeverityModel` in `severity.py` using the supplied XGBoost model: ChemBERTa + TxGNN embeddings (category/PK/PD left NaN, as in the reference `predict.py`), both drug orders averaged, DDInter IDs matched from graph drug names.
- Class order is alphabetical (0=Major, 1=Minor, 2=Moderate) per the notebook's `LabelEncoder`; this supersedes the earlier assumed order.
- Drugs without a name match or embedding report `Unknown`; if `xgboost` or the model files are missing, the API still starts with severity `Unknown`.
- Added `xgboost` to requirements and moved `chem_dict.pkl`, `txgnn_dict.pkl`, `drugname_to_ids.pkl` into `models/`; kept the training notebook and `predict.py` in `notebooks/`. Smoke-tested in `backend/.venv` (Python 3.12.3, xgboost 3.4.1): model loads in ~7 s; 268 of 297 in-graph NLEM drugs and 1,204 of 1,744 graph drugs match DDInter; not yet checked against the notebook metrics.

## 2026-12-17 (severity-only mode)

- Added opt-in `MEDISAFE_SEVERITY_ONLY=1`: starts without the GNN checkpoint (torch/dgl are imported lazily) and returns severity per pair, with `interaction_model_loaded: false`, `prediction.confidence: null`, and no interaction type.
- Verified live through the Vite proxy: simvastatin + amiodarone shows Major.
- Run: `MEDISAFE_SEVERITY_ONLY=1 .venv/bin/uvicorn main:app --port 8000` from `backend/`.

## 2026-12-17 (checkpoint handoff)

- Switched interaction descriptions to the verified `results/graphs/relation_names.json` generated for the trained model; rejects incomplete maps when loading full mode.
- Added a clear missing-checkpoint startup error and exposed full/severity-only mode plus interaction-model availability through `/api/health`.
- Added configurable CORS origins and documented the model path, environment, startup, validation, and DDInter-data limitations.

## 2026-12-18 (checkpoint integrated)

- Integrated `best_graph_classifier.pth` (86 relations); `/api/health` reports `mode: full` with both models loaded. Load ~6 s; 10 pairs in ~3.8 s on CPU (torch 2.2.1, dgl 2.1.0, Python 3.12.3).
- Neighbour sampling is now seeded per pair, so a pair's score no longer changes with the other selected drugs.
- Not yet compared against `predictions.npz` (file not available), so `check_predictor.py` is unrun.

## 2026-12-18 (severity aliases)

- Added `ALIASES` in `severity.py` so 5 NLEM drugs (ipratropium bromide, oxymetazoline, benzocaine, benzoyl peroxide, silver sulfadiazine) match DDInter's differently named entries. Unmatched NLEM drugs: 29 -> 24.
- The remaining 24 are absent from DDInter or only have look-alikes (cisatracurium, colistimethate, methimazole), so they stay `Unknown`.

## 2026-12-18 (docs for self-contained layout)

- Updated DEVELOPMENT.md, README and `.env.example` for the teammate's self-contained layout: model and severity files go in untracked `backend/models/`; `MEDISAFE_KG_ROOT` no longer exists.
- `check_predictor.py` no longer imports the removed `KG_ROOT`; it reads `data/splits/test.txt` and `models/predictions.npz`.

## 2026-12-18 (template severity fallback)

- Added `data/template_severity.json`: DDInter-derived severity per interaction template (62 templates with data: 50 Moderate, 11 Major, 1 Minor; 28 `null`). Built by joining DDInter pair severities to the graph's labelled edges and taking the majority per template.
- `checker.py` now falls back to it when the XGBoost model returns Unknown for a significant pair (62 of 86 relations covered). `severity.source` is `"model"` or `"template"`; template values have `probability: null`.

- Re-tracked the small severity files in `models/` so a fresh clone only needs the (gitignored) `.pth` checkpoint.

- The 67 MB checkpoint is now tracked too, so a fresh clone runs in full mode with no manual steps.

## 2026-12-19 (conservative severity name matching)

- Added Unicode, punctuation and case normalization plus matching for known terminal route tags; DrugBank primary names, NLEM names, all catalogue synonyms and reviewed aliases are checked against normalized name-keyed embedding names.
- Salt/formulation names remain distinct unless explicitly aliased; no fuzzy matches are applied automatically.
- Preserved every previously working DDInter-ID embedding mapping, then added Lokesh's name-keyed ChemBERTa and TxGNN tables as a fallback for unmatched drugs. Missing ChemBERTa is represented with NaN while TxGNN remains required, matching the supplied reference predictor.
- Usable severity coverage increased from 1,209/1,744 to 1,721/1,744 graph drugs (69.3% -> 98.7%); in-graph NLEM coverage is 295/297 (99.3%). No model retraining or embedding generation.
- Added focused tests for normalization, route variants, synonym lookup and look-alike rejection.
- Added `audit_severity_mapping.py` and generated `data/severity_drug_mapping.json` to record matched embedding names, match method and review status per graph drug.
- API severity now includes `method`: `chembert_txgnn`, `txgnn_only`, `template` or `unknown`; embedding-method details are not shown in the UI.
