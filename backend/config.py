"""Paths and settings. The model and data live in the knowddi-kg-builder repo."""

import os

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))

# Location of the knowddi-kg-builder repo (override with MEDISAFE_KG_ROOT).
KG_ROOT = os.path.normpath(os.environ.get(
    "MEDISAFE_KG_ROOT", os.path.join(BACKEND_DIR, "..", "..", "knowddi-kg-builder")))

PYTORCH_DIR = os.path.join(KG_ROOT, "pytorch")          # model class code
MODEL_PATH = os.environ.get(
    "MEDISAFE_MODEL", os.path.join(KG_ROOT, "results", "best_graph_classifier.pth"))

NODE2ID = os.path.join(KG_ROOT, "raw_data", "Drugbank", "node2id.json")
ID2REL = os.path.join(KG_ROOT, "raw_data", "Drugbank", "id2rel.txt")
DRUGS_CSV = os.path.join(KG_ROOT, "drugbank_drugs.csv")
NLEM_FILES = [os.path.join(KG_ROOT, "MAPPED_286.json"),
              os.path.join(KG_ROOT, "APPENDED_34.json")]
KNOWN_DDI_FILES = [os.path.join(KG_ROOT, "data", "drugbank", f"{s}.txt")
                   for s in ("train", "valid", "test")]

# Below this top probability a pair is reported as "no significant
# interaction detected". Placeholder — to be tuned on the validation set.
CONFIDENCE_THRESHOLD = float(os.environ.get("MEDISAFE_THRESHOLD", "0.5"))

MAX_DRUGS = 8   # 8 drugs -> 28 pairs, ~30 s on a laptop CPU
