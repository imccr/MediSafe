"""Paths and settings. The model and data live in the knowddi-kg-builder repo."""

import os

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))

# Location of the knowddi-kg-builder repo (override with MEDISAFE_KG_ROOT).
KG_ROOT = os.path.normpath(os.environ.get(
    "MEDISAFE_KG_ROOT", os.path.join(BACKEND_DIR, "..", "..", "knowddi-kg-builder")))

PYTORCH_DIR = os.path.join(KG_ROOT, "pytorch")          # model class code
MODEL_PATH = os.environ.get(
    "MEDISAFE_MODEL", os.path.join(KG_ROOT, "results", "best_graph_classifier.pth"))
RELATION_NAMES = os.environ.get(
    "MEDISAFE_RELATIONS",
    os.path.join(KG_ROOT, "results", "graphs", "relation_names.json"),
)

NODE2ID = os.path.join(KG_ROOT, "raw_data", "Drugbank", "node2id.json")
DRUGS_CSV = os.path.join(KG_ROOT, "drugbank_drugs.csv")
NLEM_FILES = [os.path.join(KG_ROOT, "MAPPED_286.json"),
              os.path.join(KG_ROOT, "APPENDED_34.json")]
KNOWN_DDI_FILES = [os.path.join(KG_ROOT, "data", "drugbank", f"{s}.txt")
                   for s in ("train", "valid", "test")]

# Below this top probability a pair is reported as "no significant
# interaction detected". Placeholder — to be tuned on the validation set.
CONFIDENCE_THRESHOLD = float(os.environ.get("MEDISAFE_THRESHOLD", "0.5"))

SEVERITY_DIR = os.environ.get("MEDISAFE_SEVERITY_DIR", os.path.join(BACKEND_DIR, "models"))
SEVERITY_MODEL = os.path.join(SEVERITY_DIR, "ddi_severity_xgboost.json")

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
