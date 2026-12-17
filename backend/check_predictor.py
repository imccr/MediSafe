"""
check_predictor.py — prove the app's predictor gives the same answers as
training did, before trusting it in the demo.

Compares DDIPredictor against results/predictions.npz on a random sample of
test pairs. predictions.npz rows follow the order of the test split the model
was evaluated on; for the Checkpoint B model that is raw_data/Drugbank/test.txt.

    python check_predictor.py [n_pairs]
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import KG_ROOT as ROOT, MODEL_PATH  # noqa: E402
from predictor import DDIPredictor  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
MODEL = MODEL_PATH
NPZ = os.path.join(ROOT, "results/predictions.npz")
TEST = os.path.join(ROOT, "raw_data/Drugbank/test.txt")   # Checkpoint B test split

ref = np.load(NPZ)
test = np.loadtxt(TEST, dtype=int)
assert (test[:, 2] == ref["labels"]).all(), "test.txt order does not match predictions.npz"

rng = np.random.default_rng(0)
idx = np.sort(rng.choice(len(test), size=N, replace=False))
pairs = [(h, t) for h, t, _ in test[idx]]

t0 = time.time()
p = DDIPredictor(MODEL)
print(f"model loaded in {time.time() - t0:.1f} s")

t0 = time.time()
probs = p.predict_ids(pairs)
dt = time.time() - t0
mine = probs.argmax(1)

ref_pred = ref["scores"][idx]
truth = ref["labels"][idx]
agree = (mine == ref_pred).mean()
print(f"{N} pairs in {dt:.1f} s ({dt / N * 1000:.0f} ms/pair)")
print(f"same answer as training-time predictions : {agree:.1%}")
print(f"accuracy vs true labels — app            : {(mine == truth).mean():.1%}")
print(f"accuracy vs true labels — training       : {(ref_pred == truth).mean():.1%}")
print(f"mean |prob difference| on training's answer: "
      f"{np.abs(probs[np.arange(N), ref_pred] - ref['probs'][idx, ref_pred]).mean():.3f}")
