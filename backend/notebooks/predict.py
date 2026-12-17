import numpy as np
import xgboost as xgb

# ---------------- Load assets (you already have these in memory) ----------------
# chem_dict, txgnn_dict, drugname_to_ids must already be defined

model = xgb.XGBClassifier()          # use XGBRegressor if it's a regressor
model.load_model("/kaggle/working/xgboost_model.json")   # <- your model path

CHEM_DIM, TXGNN_DIM = 384, 512
N_CAT, N_PK, N_PD = 7, 5, 9

# Case-insensitive name lookup
name_lookup = {k.strip().lower(): v for k, v in drugname_to_ids.items()}


def get_ids(drug_name: str) -> list:
    key = drug_name.strip().lower()
    if key not in name_lookup:
        raise ValueError(f"Drug '{drug_name}' not found in drugname_to_ids.")
    ids = name_lookup[key]
    if isinstance(ids, str):
        ids = [ids]
    ids = [i for i in ids if i in chem_dict and i in txgnn_dict]
    if not ids:
        raise ValueError(f"No ChemBERTa/TxGNN embeddings found for '{drug_name}'.")
    return ids


def get_emb(emb_dict, ddinter_id, dim, label):
    emb = np.asarray(emb_dict[ddinter_id], dtype=np.float32).ravel()
    if emb.shape[0] != dim:
        raise ValueError(f"{label} embedding for {ddinter_id} has size {emb.shape[0]}, expected {dim}.")
    return emb


def build_features(id_a: str, id_b: str) -> np.ndarray:
    category = np.full(N_CAT, np.nan, dtype=np.float32)
    pk       = np.full(N_PK,  np.nan, dtype=np.float32)
    pd_      = np.full(N_PD,  np.nan, dtype=np.float32)

    chem = np.concatenate([
        get_emb(chem_dict, id_a, CHEM_DIM, "ChemBERTa"),
        get_emb(chem_dict, id_b, CHEM_DIM, "ChemBERTa"),
    ])
    txgnn = np.concatenate([
        get_emb(txgnn_dict, id_a, TXGNN_DIM, "TxGNN"),
        get_emb(txgnn_dict, id_b, TXGNN_DIM, "TxGNN"),
    ])

    X = np.concatenate([category, pk, pd_, chem, txgnn]).reshape(1, -1)
    assert X.shape[1] == 1813, f"Feature dim is {X.shape[1]}, expected 1813"
    return X

classes = ['Major', 'Minor', 'Moderate']   # same order as le.classes_

def predict_interaction(drug_a: str, drug_b: str):
    results = []
    for ia in get_ids(drug_a):
        for ib in get_ids(drug_b):
            # Predict both orderings and average, so the result doesn't depend on input order
            p_ab = model.predict_proba(build_features(ia, ib))[0]
            p_ba = model.predict_proba(build_features(ib, ia))[0]
            proba = (p_ab + p_ba) / 2

            cls = int(np.argmax(proba))
            results.append({
                "drug_a": drug_a,
                "drug_b": drug_b,
                "id_a": ia,
                "id_b": ib,
                "prediction": classes[cls],
                "confidence": f"{proba[cls]:.1%}",
                "probabilities": {c: f"{p:.1%}" for c, p in zip(classes, proba)},
                "A_then_B": {c: f"{p:.1%}" for c, p in zip(classes, p_ab)},
                "B_then_A": {c: f"{p:.1%}" for c, p in zip(classes, p_ba)},
            })
    return results


if __name__ == "__main__":
    a = input("Enter Drug A name: ")
    b = input("Enter Drug B name: ")
    try:
        for r in predict_interaction(a, b):
            print(f"\n{r['drug_a']} + {r['drug_b']}  ({r['id_a']} / {r['id_b']})")
            print(f"Prediction : {r['prediction']} ({r['confidence']})")
            print(f"Averaged   : {r['probabilities']}")
            print(f"A then B   : {r['A_then_B']}")
            print(f"B then A   : {r['B_then_A']}")
    except ValueError as e:
        print("Error:", e)