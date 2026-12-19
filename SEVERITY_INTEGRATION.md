# Severity coverage update

## What was missing

KnowDDI identifies medicines through DrugBank graph nodes. The original severity
path matched their names to DDInter IDs, then required both ChemBERTa and TxGNN
embeddings. Failure to resolve either drug prevented pair-specific severity;
the existing interaction-template fallback could still apply.

These are representative drugs checked against the actual old and new lookup:

| Medicine | Why the original severity path failed | Current result |
|---|---|---|
| Riboflavin | No usable old DDInter mapping; absent from the new ChemBERTa table, but present in the larger TxGNN table | TxGNN-only model severity available |
| Carprofen | Same: no usable old mapping; only the new TxGNN vector is available | TxGNN-only model severity available |
| Thiamine | Same: no usable old mapping; only the new TxGNN vector is available | TxGNN-only model severity available |
| Domperidone | Same: no usable old mapping; only the new TxGNN vector is available | TxGNN-only model severity available |
| Gliclazide | Same: no usable old mapping; only the new TxGNN vector is available | TxGNN-only model severity available |
| Benzathine benzylpenicillin | No usable old mapping or confirmed match in the new TxGNN table | Template fallback if available; otherwise Unknown |
| Sodium Nitrite | No usable old mapping or confirmed match in the new TxGNN table | Template fallback if available; otherwise Unknown |

## What we changed

- Kept the existing XGBoost weights and all previously working DDInter mappings.
- Added Lokesh's name-keyed tables: 1,620 ChemBERTa entries and 7,957 TxGNN
  entries, converted for the existing NumPy runtime without changing Python.
- For previously unresolved drugs, match names and synonyms using conservative
  normalization and reviewed aliases. No automatic fuzzy matching or blanket
  salt removal.
- Require TxGNN for both drugs. Missing ChemBERTa blocks are supplied as `NaN`,
  following the teammate's reference predictor. Average predictions for both
  drug orders as before.
- Keep inference-method information in the API; no extra TxGNN-only UI marker.

## Result and checks

| Usable per-drug model coverage | Before | Now |
|---|---:|---:|
| All graph medicines | 1,209 / 1,744 (69.3%) | 1,721 / 1,744 (98.7%) |
| In-graph NLEM medicines | 273 / 297 (91.9%) | 295 / 297 (99.3%) |

Both medicines need coverage for pair-specific model severity. These numbers
measure embedding availability, **not accuracy** or coverage of all 320 directory
entries.

All 1,209 old mappings were preserved; 100 sampled previously supported pairs
had identical classes and probabilities. Thirteen backend tests and the frontend
build passed, and the UI flow was manually checked.

**Still needed:** evaluate TxGNN-only predictions on held-out labelled pairs.
Successful inference does not establish accuracy when ChemBERTa features are
missing. Twenty-three graph drugs, including the two NLEM drugs above, still
lack usable TxGNN matches. No model was retrained and no new embeddings were
generated.

The complete lookup audit is in
[backend/data/severity_drug_mapping.json](backend/data/severity_drug_mapping.json).
