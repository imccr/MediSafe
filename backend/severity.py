"""
Severity model hook — to be filled in with the teammate's trained model.

The severity model (XGBoost) takes the interaction type predicted by the GNN,
turned into its PK/PD feature vector exactly as in training, and returns
Minor / Moderate / Major with a probability.

Until the trained model and its feature-building code arrive, every pair gets
"Unknown". "Unknown" must never be shown as "no risk".

Hand-off needed from the teammate:
  1. the model file (+ XGBoost version it was saved with)
  2. the feature-building code: rel_id (0-85) [+ drug IDs] -> feature vector
  3. the order of the output classes (XGBoost often sorts them alphabetically)
"""

LEVELS = ("Major", "Moderate", "Minor", "Unknown")   # most -> least severe


class SeverityModel:
    def __init__(self):
        self.loaded = False   # set True once the real model is wired in

    def predict(self, rel_id, drug_a, drug_b):
        """Returns (level, probability or None)."""
        return "Unknown", None
