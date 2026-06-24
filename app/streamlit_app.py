"""
MediSafe Nepal — Streamlit Web Application
============================================
A web interface for doctors, pharmacists and patients to check drug-drug
interactions and screen polypharmacy regimens.

Run:
    streamlit run app/streamlit_app.py
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import streamlit as st
import torch

from src.inference.predictor import DDIPredictor
from src.nepal.drug_mapper import DrugMapper
from src.nepal.severity_engine import SeverityEngine, Severity
from src.nepal.polypharmacy import PolypharmacyScreener

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title='MediSafe Nepal',
    page_icon='💊',
    layout='wide',
)

# ---------------------------------------------------------------------------
# Load model (cached — runs only once per session)
# ---------------------------------------------------------------------------
MODEL_PATH = os.getenv('MODEL_PATH', 'experiments/medisafe_drugbank/best_graph_classifier.pth')
DATA_DIR   = os.getenv('DATA_DIR',   'data/drugbank')
NLEM_PATH  = os.getenv('NLEM_PATH',  'data/raw/nlem_nepal_2021.json')
NODE2ID    = os.getenv('NODE2ID',    'data/drugbank/node2id.json')


@st.cache_resource(show_spinner='Loading MediSafe Nepal model …')
def load_resources():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    predictor = DDIPredictor(MODEL_PATH, DATA_DIR, device=device)
    mapper    = DrugMapper(NLEM_PATH, NODE2ID)
    severity  = SeverityEngine()
    screener  = PolypharmacyScreener(predictor, mapper, severity)
    return predictor, mapper, severity, screener


# ---------------------------------------------------------------------------
# Severity colour helpers
# ---------------------------------------------------------------------------
_BADGE = {
    'CRITICAL': '🔴 CRITICAL',
    'MODERATE': '🟡 MODERATE',
    'LOW':      '🟢 LOW',
}
_BG = {
    'CRITICAL': '#ffd7d7',
    'MODERATE': '#fff4d7',
    'LOW':      '#d7f5d7',
}


def severity_badge(sev: str) -> str:
    return _BADGE.get(sev, sev)


def severity_bg(sev: str) -> str:
    return _BG.get(sev, '#ffffff')


def interaction_card(result: dict):
    bg = severity_bg(result['severity'].value if hasattr(result['severity'], 'value') else result['severity'])
    sev_str = result['severity'].value if hasattr(result['severity'], 'value') else result['severity']
    with st.container():
        st.markdown(
            f"""
            <div style="background:{bg}; padding:12px; border-radius:8px; margin-bottom:10px;">
                <b>{result['drug1']}</b> + <b>{result['drug2']}</b>
                &nbsp;&nbsp; {severity_badge(sev_str)}
                &nbsp;&nbsp; Confidence: {result['confidence']*100:.1f}%
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander('Details & Recommendation'):
            st.write(f"**Interaction:** {result['description']}")
            st.info(f"**Recommendation:** {result['recommendation']}")
            nlem1 = '✅ NLEM' if result['drug1_nlem'] else '⚠️ Non-NLEM'
            nlem2 = '✅ NLEM' if result['drug2_nlem'] else '⚠️ Non-NLEM'
            st.caption(f"{result['drug1']}: {nlem1}  |  {result['drug2']}: {nlem2}  |  DDI class: {result['class_id']}")


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------
st.title('💊 MediSafe Nepal')
st.markdown(
    'Drug-Drug Interaction Prediction & Polypharmacy Screening  \n'
    '*Powered by Knowledge-Subgraph-Enhanced GNN · DrugBank + Hetionet · NLEM Nepal 2021*'
)
st.divider()

if not os.path.exists(MODEL_PATH):
    st.error(
        f'Trained model not found at `{MODEL_PATH}`.  \n'
        'Please train the model first: `python train.py --experiment_name medisafe_drugbank`'
    )
    st.stop()

predictor, mapper, severity_engine, screener = load_resources()

# Tabs
tab_screen, tab_pair, tab_about = st.tabs(['Polypharmacy Screen', 'Single Pair Check', 'About'])

# ── Tab 1: Polypharmacy screening ──────────────────────────────────────────
with tab_screen:
    st.subheader('Enter all drugs the patient is taking')
    drug_input = st.text_area(
        'Drug names (one per line or comma-separated)',
        placeholder='Warfarin\nAspirin\nMetformin\nAmlodipine',
        height=150,
    )
    threshold = st.slider('Confidence threshold', 0.0, 1.0, 0.30, 0.05,
                          help='Pairs below this confidence are shown as "no interaction"')

    if st.button('Screen for Interactions', type='primary'):
        raw = drug_input.replace(',', '\n').strip()
        drug_list = [d.strip() for d in raw.splitlines() if d.strip()]
        if len(drug_list) < 2:
            st.warning('Please enter at least 2 drug names.')
        else:
            with st.spinner(f'Checking {len(drug_list)*(len(drug_list)-1)//2} pairs …'):
                screener.threshold = threshold
                result = screener.screen(drug_list)

            summary = result['summary']
            c1, c2, c3, c4 = st.columns(4)
            c1.metric('Total Pairs', summary['total_pairs'])
            c2.metric('🔴 Critical', summary['critical'])
            c3.metric('🟡 Moderate', summary['moderate'])
            c4.metric('🟢 Low', summary['low'])
            st.divider()

            # Drug status
            st.subheader('Drug Recognition Status')
            for d in result['drugs']:
                icon = '✅' if d['status'] == 'mapped' else ('⚠️' if d['status'] == 'mapped_non_nlem' else '❌')
                nlem = '(NLEM)' if d['in_nlem'] else '(Non-NLEM)'
                st.write(f"{icon} **{d['name']}** {nlem} — {d['status']}")

            # Errors
            if result['errors']:
                st.error('Some drugs could not be processed:')
                for e in result['errors']:
                    st.write(f"- {e.get('drug', e.get('pair', ''))}: {e['message']}")

            # Interactions
            if result['interactions']:
                st.subheader('Detected Interactions (ranked by severity)')
                for r in result['interactions']:
                    interaction_card(r)
            else:
                st.success('No significant interactions detected.')

            # No interaction section
            if result['no_interaction']:
                with st.expander(f"Pairs with no significant interaction ({len(result['no_interaction'])})"):
                    for r in result['no_interaction']:
                        st.write(f"- {r['drug1']} + {r['drug2']} (confidence {r['confidence']*100:.1f}%)")

# ── Tab 2: Single pair check ───────────────────────────────────────────────
with tab_pair:
    st.subheader('Check a single drug pair')
    col1, col2 = st.columns(2)
    with col1:
        drug1 = st.text_input('Drug 1', placeholder='e.g. Warfarin')
    with col2:
        drug2 = st.text_input('Drug 2', placeholder='e.g. Aspirin')

    threshold_pair = st.slider(
        'Confidence threshold', 0.0, 1.0, 0.30, 0.05, key='pair_threshold'
    )

    if st.button('Check Interaction', type='primary'):
        if not drug1 or not drug2:
            st.warning('Please enter both drug names.')
        else:
            d1_info = mapper.lookup(drug1)
            d2_info = mapper.lookup(drug2)
            errs = [d for d in [d1_info, d2_info] if d['node_id'] is None]
            if errs:
                for e in errs:
                    st.error(f"'{e['name']}' could not be mapped: {e['status']}")
            else:
                with st.spinner('Running prediction …'):
                    class_id, confidence = predictor.predict(d1_info['node_id'], d2_info['node_id'])

                if confidence < threshold_pair:
                    st.success(
                        f'No significant interaction detected between **{drug1}** and **{drug2}**.'
                    )
                    st.caption(f'Model confidence: {confidence*100:.1f}%')
                else:
                    info = severity_engine.get_info(class_id, drug1, drug2)
                    sev = info['severity'].value
                    st.markdown(
                        f"""
                        <div style="background:{severity_bg(sev)};padding:14px;border-radius:8px;">
                        <h3>{severity_badge(sev)}</h3>
                        <b>Confidence:</b> {confidence*100:.1f}%
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.write(f"**Interaction:** {info['description']}")
                    st.info(f"**Recommendation:** {info['recommendation']}")
                    nlem1 = '✅ in NLEM 2021' if d1_info['in_nlem'] else '⚠️ not in NLEM 2021'
                    nlem2 = '✅ in NLEM 2021' if d2_info['in_nlem'] else '⚠️ not in NLEM 2021'
                    st.caption(f"{drug1}: {nlem1}  |  {drug2}: {nlem2}  |  DDI class index: {class_id}")

# ── Tab 3: About ──────────────────────────────────────────────────────────
with tab_about:
    st.markdown(
        """
        ## MediSafe Nepal

        **MediSafe Nepal** is a drug-drug interaction (DDI) prediction and polypharmacy screening
        system tailored to Nepal's clinical context.

        ### Architecture
        The prediction backbone is the **KnowDDI** knowledge-subgraph-enhanced graph neural network
        (Wang et al., 2024), which achieves **91.53% F1** and **93.17% accuracy** on the DrugBank
        benchmark.

        | Stage | Description |
        |-------|-------------|
        | 1 | Combined Network: DrugBank DDI graph + Hetionet biomedical KG |
        | 2 | GraphSAGE: 32-dim generic embeddings for all 33,765 nodes |
        | 3 | Drug-flow subgraph extraction (2-hop, path length ≤ 4) |
        | 4 | Knowledge subgraph refinement (3 iterations: prune + add similarity edges) |
        | 5 | Linear classifier → 86 DDI interaction types |

        ### Nepal-specific contributions
        - **NLEM Nepal 2021 mapping**: 196 of 324 DDI-relevant essential medicines mapped
        - **Severity classification**: All 86 types labelled Critical / Moderate / Low
        - **Plain-language recommendations** for Nepali clinicians and pharmacists
        - **Polypharmacy screening**: All pairwise checks, ranked by danger
        - **REST API** for pharmacy billing software integration

        ### Team
        | Name | Roll No. |
        |------|----------|
        | Amrit Sapkota | THA079BCT003 |
        | Kushal Shah | THA079BCT021 |
        | Lokesh Yadav | THA079BCT022 |
        | Shishir Timilsina | THA079BCT040 |

        *Tribhuvan University, Institute of Engineering, Thapathali Campus — BCT 2079*
        """
    )
