"""Paths and settings. Self-contained: model, code and data live under backend/."""

import os

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
_DATA = os.path.join(BACKEND_DIR, "data")

PYTORCH_DIR = os.path.join(BACKEND_DIR, "pytorch")      # model class code
MODEL_PATH = os.environ.get(
    "MEDISAFE_MODEL", os.path.join(BACKEND_DIR, "models", "best_graph_classifier.pth"))
RELATION_NAMES = os.environ.get(
    "MEDISAFE_RELATIONS", os.path.join(_DATA, "relation_names.json"))

NODE2ID = os.path.join(_DATA, "node2id.json")
DRUGS_CSV = os.path.join(_DATA, "drugbank_drugs.csv")
NLEM_FILES = [os.path.join(_DATA, "MAPPED_286.json"),
              os.path.join(_DATA, "APPENDED_34.json")]
KNOWN_DDI_FILES = [os.path.join(_DATA, "splits", f"{s}.txt")
                   for s in ("train", "valid", "test")]

# Below this top probability a pair is reported as "no significant
# interaction detected". Placeholder — to be tuned on the validation set.
CONFIDENCE_THRESHOLD = float(os.environ.get("MEDISAFE_THRESHOLD", "0.5"))

SEVERITY_DIR = os.environ.get("MEDISAFE_SEVERITY_DIR", os.path.join(BACKEND_DIR, "models"))
SEVERITY_MODEL = os.path.join(SEVERITY_DIR, "ddi_severity_xgboost.json")
# DDInter-derived severity per interaction template; fallback when the model has no answer.
TEMPLATE_SEVERITY = os.path.join(_DATA, "template_severity.json")
PK_PD_DATA = os.path.join(_DATA, "pk_pd.json")
SEVERITY_MAPPING_AUDIT = os.path.join(_DATA, "severity_drug_mapping.json")

# Dev preview without the GNN checkpoint: only severity is predicted.
SEVERITY_ONLY = os.environ.get("MEDISAFE_SEVERITY_ONLY") == "1"

CORS_ORIGINS = [
    origin.strip()
    for origin in os.environ.get(
        "MEDISAFE_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,"
        "http://localhost:5174,http://127.0.0.1:5174,"
        "http://localhost:5175,http://127.0.0.1:5175",
    ).split(",")
    if origin.strip()
]

MAX_DRUGS = 8   # 8 drugs -> 28 pairs, ~30 s on a laptop CPU
