# 💊 MediSafe Nepal

> GNN-Based Drug-Drug Interaction Prediction & Polypharmacy Screening for Nepal

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white)
![DGL](https://img.shields.io/badge/DGL-Graph_Learning-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_UI-FF4B4B?logo=streamlit&logoColor=white)

</div>

---

## 👥 Contributors

<div align="center">

| Name | Roll No. | Module |
|---|---|---|
| **Amrit Sapkota** | THA079BCT003 | Model Training & Architecture |
| **Kushal Shah** | THA079BCT021 | REST API & Backend |
| **Lokesh Yadav** | THA079BCT022 | Nepal Drug Mapping & Severity Engine |
| **Shishir Timilsina** | THA079BCT040 | Inference Engine & Web Application |

**Supervisor:** Er. Anup Shrestha  
**Institution:** Tribhuvan University, Institute of Engineering, Thapathali Campus  
**Program:** Bachelor of Computer Engineering (BCT) · Batch 2079 · June 2026

</div>

---

## 🧠 About

MediSafe Nepal predicts whether two or more drugs interact, classifies the interaction into **one of 86 specific types**, assigns a **severity level** (Critical / Moderate / Low), and gives a **plain-language clinical recommendation** — designed for doctors, pharmacists, and patients in Nepal where no such digital tool currently exists.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🔬 **DDI Prediction** | 86 interaction types · 91.53% F1 · 93.17% Accuracy |
| 🇳🇵 **Nepal-Specific** | 196 NLEM Nepal 2021 essential medicines mapped |
| ⚠️ **Severity Engine** | Every interaction labelled Critical / Moderate / Low |
| 💊 **Polypharmacy Screen** | All n(n−1)/2 pairs checked and ranked by danger |
| 🌐 **Web App** | Streamlit UI — no ML knowledge required |
| 🔌 **REST API** | FastAPI endpoint for pharmacy billing integration |

---

## 🏗️ Architecture

```
  DrugBank DDI ──┐
  (1,710 drugs)  ├──► Combined Network ──► GraphSAGE (32-dim)
  Hetionet KG ───┘    (33,765 nodes)
                             │
                  Drug-Flow Subgraph Extraction (2-hop)
                             │
                  GSL Refinement · T=3 iterations
                             │
                  Linear Classifier → 86 DDI types
                             │
         Nepal Mapper · Severity Engine · Web UI / API
```

| Stage | Description |
|---|---|
| **1** | Merge DrugBank DDI graph + Hetionet KG |
| **2** | GraphSAGE — 32-dim generic node embeddings |
| **3** | Extract drug-flow subgraph per pair (path ≤ 4) |
| **4** | Refine: prune weak edges, add similarity edges |
| **5** | Predict: head + tail + subgraph → softmax over 86 types |

---

## 📊 Performance

| Metric | Score |
|---|---|
| F1 Score (macro) | **91.53%** |
| Accuracy | **93.17%** |
| Cohen's Kappa | **91.89%** |

---

## 📁 Project Structure

```
MediSafe-Nepal/
├── train.py                     # Training entry point
├── data/
│   ├── drugbank/                # DrugBank + Hetionet (KnowDDI format)
│   └── raw/nlem_nepal_2021.json # NLEM 2021 drug mapping
├── src/
│   ├── model/                   # GraphSAGE · GSL · Classifier
│   ├── data_processor/          # Subgraph extraction · LMDB dataset
│   ├── manager/                 # Trainer · Evaluator
│   ├── utils/                   # Graph · data · init utilities
│   ├── nepal/                   # Drug mapper · Severity engine · Polypharmacy
│   └── inference/               # DDI Predictor
├── api/                         # FastAPI REST API
└── app/streamlit_app.py         # Web UI
```

---

## 🚀 Getting Started

```bash
# 1. Clone
git clone https://github.com/imccr/MediSafe-Nepal.git
cd MediSafe-Nepal
pip install -r requirements.txt

# 2. Train
python train.py --gpu 0 --dataset drugbank --experiment_name medisafe_drugbank

# 3. Web App
streamlit run app/streamlit_app.py

# 4. REST API
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

---

## 📄 References

- Wang et al. (2024) — *KnowDDI: Knowledge-Subgraph-Enhanced GNN for DDI Prediction*
- DrugBank · Hetionet · NLEM Nepal 2021

---

<div align="center">
  <sub>Built with ❤️ for Nepal's healthcare system</sub>
</div>
