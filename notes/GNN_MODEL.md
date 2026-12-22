# MediSafe Nepal — GNN Model (KnowDDI) deep-dive

The interaction-type model: given two drugs, predict **which of 86 interaction
types** they have, with a confidence. This is the counterpart to
[SEVERITY_MODEL.md](SEVERITY_MODEL.md) (which only rates Major/Moderate/Minor).
Written to be read cold.

---

## 1. What this model does

- **Input:** two drugs (as graph node IDs).
- **Output:** a probability over **86 DrugBank interaction types** (e.g. "Drug1
  may increase the anticoagulant activities of Drug2"). Highest = the prediction;
  its probability = the confidence.
- **Model family:** **KnowDDI** — a Graph Neural Network (GNN) that reasons over a
  **knowledge graph** of drugs and biomedical entities.

It answers *what kind* of interaction. Severity answers *how dangerous*. Two
separate models, run per pair.

---

## 2. Why a graph model (the key idea)

A drug's behaviour is defined by its **connections**: what it targets, which
pathways it hits, which drugs it is already known to interact with. KnowDDI
represents all of that as a **graph**:

- **Nodes** = drugs + biomedical entities.
- **Edges** = known relationships (interactions, targets, etc.).

To judge a new pair (A, B), the model looks at the **neighbourhood around A and B**
and learns "pairs sitting in this kind of local structure tend to be interaction
type X." This is why it is accurate for drugs it has seen — but also why it is
**transductive**: a drug with **no node in the graph cannot be scored at all**
(see [PROJECT_NOTES.md](PROJECT_NOTES.md) — the 1,744-drug limit).

---

## 3. How one prediction is computed (the pipeline)

From `backend/predictor.py`. For a pair (head, tail):

1. **Cut a 2-hop enclosing subgraph.**
   Find every node within **2 hops** of the head and within 2 hops of the tail,
   keep the **overlap** (the "enclosing" region between them), capped at
   **50 nodes per hop** for speed. This small subgraph is the local neighbourhood
   that decides the interaction.
2. **Label the nodes.**
   Mark which node is the head, which is the tail, and how far each other node sits
   from them (distance labels). The direct head↔tail edge is **removed** so the
   model can't cheat by seeing the answer.
3. **Build a directed relational digraph** (3 "dig" layers) — the structured form
   the network reads.
4. **Model forward pass → softmax** over the 86 types → the probabilities.

### Direction matters
The model is **directional** ("A acts on B" ≠ "B acts on A"). So the app scores
**both orders** of each pair and keeps the **more confident** one
(`checker.py`). That ordering becomes the head→tail in the sentence shown.

---

## 4. The architecture (what's inside the `.pth`)

The saved model is a **whole pickled object** (`best_graph_classifier.pth`,
~65 MB) containing the network **and** the graph it was trained on. Main parts:

- **GraphSAGE embedding model** — produces an embedding for every node by
  **aggregating its neighbours' features** (SAGE = Sample-and-AggreGatE). This runs
  once over the whole graph; the app caches it since it doesn't depend on the pair.
- **GSL model (Graph Structure Learning)** — refines the subgraph, learning which
  connections matter for this pair rather than trusting the raw edges blindly.
- **Classifier head** — pools the head/tail node representations and outputs the
  86-way score.

Because the graph is stored **inside** the model, the predictor "always matches the
model it loads — no external data files needed" for scoring.

---

## 5. How it was trained

- **Data:** DrugBank DDI edges split into train / valid / test, plus the background
  knowledge graph (drug–entity edges). Splits are in `backend/data/splits/`.
- **Task:** multi-class classification over 86 interaction types.
- **Loss:** cross-entropy (log-loss), optimised with gradient descent.
- **Per epoch:** validation Macro-F1 / Micro-F1 / Kappa measured; training watched
  for overfitting.
- **Where:** Checkpoint C run on Kaggle (`nepal_run_c`, torch 2.4 / dgl 2.4).

### Hyperparameters (and why — short)
| Setting | Value | Why |
|---|---|---|
| hops | **2** | captures a drug's neighbourhood without the subgraph exploding |
| epochs | **50** | loss plateaus by ~epoch 40 (graph A1); margin, no overfit |
| embedding dim | **32** | enough capacity, small enough to resist overfitting |
| learning rate | **0.005** | smooth convergence (no loss spikes); won a small sweep |
| batch size | **256** | stable gradients / memory trade-off |
| dig layers | **3** | depth of the relational digraph read per subgraph |
| max nodes/hop | 200 train / **50 serve** | caps subgraph size for speed |

These are the **KnowDDI DrugBank defaults**, confirmed with a one-at-a-time sweep
(`pytorch/hp_sweep.py`) over lr / dropout / embedding size, ranked by validation
Macro-F1. See the hyperparameter justification in
[GRAPHS_EXPLAINED.md](GRAPHS_EXPLAINED.md).

---

## 6. Results (Checkpoint C)

From `results_checkpointC/nepal_metrics.json`:

| Metric | Test |
|---|---|
| Accuracy / Micro-F1 | **0.9375** |
| Macro-F1 | **0.916** |
| Macro-precision | 0.929 |
| Macro-recall | 0.915 |
| Cohen's Kappa | 0.926 |
| ROC-AUC (one-vs-rest) | 0.9994 |

**Nepal held-out edges** (the honest, harder test, n=109): accuracy **0.872**,
macro-F1 **0.797** — lower, because these are interactions the model never saw and
is a stricter real-world check.

Every graph behind these numbers is interpreted in
[GRAPHS_EXPLAINED.md](GRAPHS_EXPLAINED.md) (A1–A9).

---

## 7. The honest weak spot

**Rare interaction types.** Common types score ~0.95+ F1; the ~16 types with ≤5
test samples score low (type 25 has **1** sample → F1 = 0). This is partly a
**measurement artifact** (with 1–2 samples F1 is all-or-nothing and swings the
macro-average epoch to epoch) and partly **too little data** to learn them.
Overall performance stays strong. Fixes (class-weighted loss, oversampling rare
edges, merging near-identical types) are in
[GRAPHS_EXPLAINED.md](GRAPHS_EXPLAINED.md) → "How to improve the rare classes".

The other limitation is **coverage, not accuracy**: only the **1,744 graph drugs**
can be scored; anything outside the training graph is out of scope (transductive).

---

## 8. Files

| File | Role |
|---|---|
| `backend/models/best_graph_classifier.pth` | the trained model + its graph |
| `backend/pytorch/` | the model class code (needed to unpickle the `.pth`) |
| `backend/predictor.py` | runs the model on any pair (subgraph → forward → softmax) |
| `backend/data/relation_names.json` | rel_id → human-readable interaction text |
| `backend/data/splits/` | train / valid / test edge lists |
| `backend/models/predictions.npz` | frozen test predictions (verification only) |

---

## 9. One-line summary

**KnowDDI cuts a 2-hop subgraph around the two drugs, runs GraphSAGE + structure
learning + a classifier over it, and outputs a probability across 86 interaction
types — accurate for the 1,744 known drugs, blind to anything outside the graph.**
