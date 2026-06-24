"""
Severity and Recommendation Engine
====================================
Maps each of the 86 DrugBank DDI interaction types (class indices 0–85)
to a severity level and plain-language recommendation for Nepali clinicians.

Severity levels:
    CRITICAL  – Avoid combination; life-threatening risk
    MODERATE  – Use with caution; monitor patient
    LOW       – Minor interaction; usually manageable

The mapping is derived from the DrugBank id2rel.txt file:
    Subject 3 → CRITICAL (risk/severity interactions: bleeding, QTc, cardiac, etc.)
    Subject 2 → MODERATE (organ toxicity, pharmacodynamic interactions)
    Subject 1 → LOW      (pharmacokinetic: absorption, metabolism, bioavailability)

Several Subject 2 classes are promoted to CRITICAL based on clinical severity
(arrhythmia, serotonin syndrome, rhabdomyolysis, severe hypoglycemia, respiratory depression).
"""

from dataclasses import dataclass
from enum import Enum


class Severity(str, Enum):
    CRITICAL = "CRITICAL"
    MODERATE = "MODERATE"
    LOW = "LOW"


@dataclass
class InteractionInfo:
    class_id: int
    drugbank_type_id: int
    description_template: str
    severity: Severity
    recommendation: str


# ---------------------------------------------------------------------------
# Master table: 86 DDI types (class index 0–85) → severity + recommendation
# Derived from data/drugbank/id2rel.txt row order (header excluded).
# ---------------------------------------------------------------------------
_DDI_TABLE: list[dict] = [
    # class 0 | DrugBank 67 | Subject 2
    {"did": 67, "desc": "#Drug1 can cause a decrease in the absorption of #Drug2 resulting in a reduced serum concentration and potentially a decrease in efficacy.",
     "sev": Severity.MODERATE, "rec": "Monitor therapeutic effect of #Drug2. Consider spacing doses apart or adjusting the dose of #Drug2 if efficacy decreases."},
    # class 1 | DrugBank 18 | Subject 1
    {"did": 18, "desc": "#Drug1 can cause an increase in the absorption of #Drug2 resulting in an increased serum concentration and potentially a worsening of adverse effects.",
     "sev": Severity.LOW, "rec": "Be aware of potential increased side effects of #Drug2. Monitor the patient and reduce dose of #Drug2 if adverse effects appear."},
    # class 2 | DrugBank 13 | Subject 1
    {"did": 13, "desc": "The absorption of #Drug2 can be decreased when combined with #Drug1.",
     "sev": Severity.LOW, "rec": "Space dosing of #Drug1 and #Drug2 by at least 2 hours to minimise absorption interference."},
    # class 3 | DrugBank 3 | Subject 1
    {"did": 3, "desc": "The bioavailability of #Drug2 can be decreased when combined with #Drug1.",
     "sev": Severity.LOW, "rec": "Consider monitoring clinical response to #Drug2 and adjust dose if needed."},
    # class 4 | DrugBank 62 | Subject 1
    {"did": 62, "desc": "The bioavailability of #Drug2 can be increased when combined with #Drug1.",
     "sev": Severity.LOW, "rec": "Watch for increased effects or toxicity of #Drug2; dose reduction may be needed."},
    # class 5 | DrugBank 47 | Subject 2
    {"did": 47, "desc": "The metabolism of #Drug2 can be decreased when combined with #Drug1.",
     "sev": Severity.MODERATE, "rec": "Decreased metabolism may raise #Drug2 blood levels. Monitor for toxicity and consider dose reduction of #Drug2."},
    # class 6 | DrugBank 4 | Subject 1
    {"did": 4, "desc": "The metabolism of #Drug2 can be increased when combined with #Drug1.",
     "sev": Severity.LOW, "rec": "Increased metabolism may reduce #Drug2 efficacy. Monitor response and adjust dose if required."},
    # class 7 | DrugBank 43 | Subject 2
    {"did": 43, "desc": "The protein binding of #Drug2 can be decreased when combined with #Drug1.",
     "sev": Severity.MODERATE, "rec": "Decreased protein binding increases free drug levels of #Drug2. Monitor for toxicity carefully."},
    # class 8 | DrugBank 75 | Subject 1
    {"did": 75, "desc": "The serum concentration of #Drug2 can be decreased when it is combined with #Drug1.",
     "sev": Severity.LOW, "rec": "Monitor therapeutic response of #Drug2; dose increase may be necessary."},
    # class 9 | DrugBank 73 | Subject 2
    {"did": 73, "desc": "The serum concentration of #Drug2 can be increased when it is combined with #Drug1.",
     "sev": Severity.MODERATE, "rec": "Elevated #Drug2 levels may cause toxicity. Monitor drug levels and clinical status; consider dose reduction."},
    # class 10 | DrugBank 77 | Subject 1
    {"did": 77, "desc": "The serum concentration of the active metabolites of #Drug2 can be increased when #Drug2 is used in combination with #Drug1.",
     "sev": Severity.LOW, "rec": "Monitor for increased pharmacological effects or toxicity of #Drug2 metabolites."},
    # class 11 | DrugBank 11 | Subject 1
    {"did": 11, "desc": "The serum concentration of the active metabolites of #Drug2 can be reduced when #Drug2 is used in combination with #Drug1 resulting in a loss in efficacy.",
     "sev": Severity.LOW, "rec": "Monitor therapeutic efficacy of #Drug2 and adjust dose if needed."},
    # class 12 | DrugBank 70 | Subject 1
    {"did": 70, "desc": "The therapeutic efficacy of #Drug2 can be decreased when used in combination with #Drug1.",
     "sev": Severity.LOW, "rec": "Monitor clinical response to #Drug2. A dose adjustment or alternative may be required."},
    # class 13 | DrugBank 8 | Subject 1
    {"did": 8, "desc": "The therapeutic efficacy of #Drug2 can be increased when used in combination with #Drug1.",
     "sev": Severity.LOW, "rec": "Monitor for enhanced effects; reduce dose of #Drug2 if excessive response occurs."},
    # class 14 | DrugBank 72 | Subject 2
    {"did": 72, "desc": "#Drug1 may decrease the excretion rate of #Drug2 which could result in a higher serum level.",
     "sev": Severity.MODERATE, "rec": "Reduced excretion raises #Drug2 levels. Monitor renal function and drug levels; consider dose adjustment."},
    # class 15 | DrugBank 65 | Subject 2
    {"did": 65, "desc": "#Drug1 may increase the excretion rate of #Drug2 which could result in a lower serum level and potentially a reduction in efficacy.",
     "sev": Severity.MODERATE, "rec": "Monitor therapeutic response; higher doses of #Drug2 may be needed."},
    # class 16 | DrugBank 58 | Subject 2
    {"did": 58, "desc": "#Drug1 may decrease the cardiotoxic activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "This combination may be protective. Inform your cardiologist and monitor cardiac status."},
    # class 17 | DrugBank 15 | Subject 1
    {"did": 15, "desc": "#Drug1 may increase the cardiotoxic activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Monitor cardiac function closely (ECG, vital signs). Avoid this combination if safer alternatives exist."},
    # class 18 | DrugBank 44 | Subject 1
    {"did": 44, "desc": "#Drug1 may increase the central neurotoxic activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Monitor for CNS toxicity (confusion, seizures). Use minimum effective doses and review necessity of both drugs."},
    # class 19 | DrugBank 80 | Subject 2
    {"did": 80, "desc": "#Drug1 may increase the hepatotoxic activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Monitor liver function tests regularly. Avoid combination in patients with pre-existing liver disease."},
    # class 20 | DrugBank 57 | Subject 2
    {"did": 57, "desc": "#Drug1 may increase the nephrotoxic activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Monitor renal function (creatinine, urine output). Ensure adequate hydration and avoid NSAIDs concurrently."},
    # class 21 | DrugBank 35 | Subject 1
    {"did": 35, "desc": "#Drug1 may increase the neurotoxic activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Monitor neurological status. Reduce doses or use alternative drugs if toxicity is suspected."},
    # class 22 | DrugBank 7 | Subject 2
    {"did": 7, "desc": "#Drug1 may increase the ototoxic activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Monitor hearing regularly. Avoid concurrent use with other ototoxic drugs. Reduce doses if feasible."},
    # class 23 | DrugBank 45 | Subject 2
    {"did": 45, "desc": "#Drug1 may decrease effectiveness of #Drug2 as a diagnostic agent.",
     "sev": Severity.MODERATE, "rec": "Consult with the radiology/pathology team before using both agents together for diagnostic purposes."},
    # class 24 | DrugBank 86 | Subject 2
    {"did": 86, "desc": "The risk of a hypersensitivity reaction to #Drug2 is increased when it is combined with #Drug1.",
     "sev": Severity.MODERATE, "rec": "Monitor for allergic reactions (rash, urticaria, anaphylaxis). Have resuscitation equipment available."},
    # class 25 | DrugBank 49 | Subject 3 → CRITICAL
    {"did": 49, "desc": "The risk or severity of adverse effects can be increased when #Drug1 is combined with #Drug2.",
     "sev": Severity.CRITICAL, "rec": "AVOID this combination if possible. If clinically necessary, closely monitor for adverse effects and have emergency support available."},
    # class 26 | DrugBank 66 | Subject 3 → CRITICAL
    {"did": 66, "desc": "The risk or severity of bleeding can be increased when #Drug1 is combined with #Drug2.",
     "sev": Severity.CRITICAL, "rec": "AVOID unless absolutely necessary. Monitor for signs of bleeding (bruising, blood in stool/urine). Check clotting parameters (PT/INR). Consider a PPI if GI bleeding is a concern."},
    # class 27 | DrugBank 50 | Subject 3 → CRITICAL
    {"did": 50, "desc": "The risk or severity of heart failure can be increased when #Drug2 is combined with #Drug1.",
     "sev": Severity.CRITICAL, "rec": "AVOID in patients with existing cardiac disease. Monitor for fluid retention, dyspnoea, and peripheral oedema. Seek cardiology consultation."},
    # class 28 | DrugBank 42 | Subject 3 → CRITICAL
    {"did": 42, "desc": "The risk or severity of hyperkalemia can be increased when #Drug1 is combined with #Drug2.",
     "sev": Severity.CRITICAL, "rec": "AVOID in patients with renal impairment. Monitor serum potassium levels frequently. Dangerous levels (>6 mmol/L) require urgent treatment."},
    # class 29 | DrugBank 31 | Subject 3 → CRITICAL
    {"did": 31, "desc": "The risk or severity of hypertension can be increased when #Drug2 is combined with #Drug1.",
     "sev": Severity.CRITICAL, "rec": "Monitor blood pressure closely. This combination may precipitate hypertensive crisis. Consider alternatives."},
    # class 30 | DrugBank 56 | Subject 3 → CRITICAL
    {"did": 56, "desc": "The risk or severity of hypotension can be increased when #Drug1 is combined with #Drug2.",
     "sev": Severity.CRITICAL, "rec": "Monitor blood pressure and heart rate. Risk of syncope and falls. Dose reduction or substitution is advised."},
    # class 31 | DrugBank 33 | Subject 3 → CRITICAL
    {"did": 33, "desc": "The risk or severity of QTc prolongation can be increased when #Drug1 is combined with #Drug2.",
     "sev": Severity.CRITICAL, "rec": "AVOID this combination. QTc prolongation can cause torsades de pointes and sudden cardiac death. Obtain baseline and follow-up ECG."},
    # class 32 | DrugBank 52 | Subject 2
    {"did": 52, "desc": "#Drug1 may decrease the analgesic activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Monitor pain control. Dose increase of #Drug2 or switch to an alternative analgesic may be necessary."},
    # class 33 | DrugBank 12 | Subject 2
    {"did": 12, "desc": "#Drug1 may decrease the anticoagulant activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Monitor coagulation status (INR/PT). Dose adjustment of the anticoagulant may be required."},
    # class 34 | DrugBank 37 | Subject 2
    {"did": 37, "desc": "#Drug1 may decrease the antihypertensive activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Monitor blood pressure. Dose adjustment of the antihypertensive or use of an alternative may be needed."},
    # class 35 | DrugBank 26 | Subject 1
    {"did": 26, "desc": "#Drug1 may decrease the antiplatelet activities of #Drug2.",
     "sev": Severity.LOW, "rec": "Monitor cardiovascular events in at-risk patients. Discuss with a cardiologist before making changes."},
    # class 36 | DrugBank 14 | Subject 1
    {"did": 14, "desc": "#Drug1 may decrease the bronchodilatory activities of #Drug2.",
     "sev": Severity.LOW, "rec": "Monitor respiratory status. Dose adjustment of the bronchodilator may be needed."},
    # class 37 | DrugBank 29 | Subject 1
    {"did": 29, "desc": "#Drug1 may decrease the diuretic activities of #Drug2.",
     "sev": Severity.LOW, "rec": "Monitor fluid balance, oedema, and blood pressure. Diuretic dose may need to be increased."},
    # class 38 | DrugBank 17 | Subject 1
    {"did": 17, "desc": "#Drug1 may decrease the neuromuscular blocking activities of #Drug2.",
     "sev": Severity.LOW, "rec": "Inform the anaesthesiology team before any procedure involving neuromuscular blockade."},
    # class 39 | DrugBank 76 | Subject 1
    {"did": 76, "desc": "#Drug1 may decrease the sedative activities of #Drug2.",
     "sev": Severity.LOW, "rec": "Monitor sedation level. Dose adjustment of the sedative may be required."},
    # class 40 | DrugBank 61 | Subject 2
    {"did": 61, "desc": "#Drug1 may decrease the stimulatory activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Monitor patient response. Alternative therapy may be needed."},
    # class 41 | DrugBank 5 | Subject 1
    {"did": 5, "desc": "#Drug1 may decrease the vasoconstricting activities of #Drug2.",
     "sev": Severity.LOW, "rec": "Monitor blood pressure and vascular tone. Dose adjustment may be required."},
    # class 42 | DrugBank 22 | Subject 2
    {"did": 22, "desc": "#Drug1 may increase the adverse neuromuscular activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Monitor for muscle weakness, tremor, or rigidity. Dose reduction or alternative may be needed."},
    # class 43 | DrugBank 69 | Subject 2
    {"did": 69, "desc": "#Drug1 may increase the analgesic activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Monitor for excessive sedation or respiratory depression. Reduce opioid doses if used."},
    # class 44 | DrugBank 2 | Subject 2
    {"did": 2, "desc": "#Drug1 may increase the anticholinergic activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Monitor for anticholinergic effects (dry mouth, urinary retention, confusion, tachycardia), especially in elderly patients."},
    # class 45 | DrugBank 6 | Subject 2
    {"did": 6, "desc": "#Drug1 may increase the anticoagulant activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Monitor coagulation (INR/PT) closely. Bleeding risk is increased. Reduce anticoagulant dose if necessary."},
    # class 46 | DrugBank 10 | Subject 1
    {"did": 10, "desc": "#Drug1 may increase the antihypertensive activities of #Drug2.",
     "sev": Severity.LOW, "rec": "Monitor blood pressure. Risk of excessive hypotension especially in elderly. Dose reduction may be needed."},
    # class 47 | DrugBank 53 | Subject 2
    {"did": 53, "desc": "#Drug1 may increase the antiplatelet activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Increased bleeding risk. Monitor for signs of bleeding. Avoid concurrent NSAIDs."},
    # class 48 | DrugBank 36 | Subject 2
    {"did": 36, "desc": "#Drug1 may increase the antipsychotic activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Monitor for excessive sedation, extrapyramidal symptoms, and QTc prolongation."},
    # class 49 | DrugBank 82 | Subject 2 → CRITICAL (arrhythmia risk)
    {"did": 82, "desc": "#Drug1 may increase the arrhythmogenic activities of #Drug2.",
     "sev": Severity.CRITICAL, "rec": "AVOID if possible. Arrhythmia can be life-threatening. Obtain ECG monitoring. Seek cardiology review before prescribing."},
    # class 50 | DrugBank 25 | Subject 1
    {"did": 25, "desc": "#Drug1 may increase the atrioventricular blocking (AV block) activities of #Drug2.",
     "sev": Severity.LOW, "rec": "Monitor heart rate and rhythm. ECG monitoring may be required."},
    # class 51 | DrugBank 54 | Subject 1
    {"did": 54, "desc": "#Drug1 may increase the bradycardic activities of #Drug2.",
     "sev": Severity.LOW, "rec": "Monitor heart rate. Caution in patients with existing conduction problems."},
    # class 52 | DrugBank 46 | Subject 1
    {"did": 46, "desc": "#Drug1 may increase the bronchoconstrictory activities of #Drug2.",
     "sev": Severity.LOW, "rec": "Avoid in asthmatic patients. Monitor respiratory status carefully."},
    # class 53 | DrugBank 16 | Subject 2
    {"did": 16, "desc": "#Drug1 may increase the central nervous system depressant (CNS depressant) activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Avoid driving or operating machinery. Risk of excessive sedation, respiratory depression. Reduce doses."},
    # class 54 | DrugBank 79 | Subject 1
    {"did": 79, "desc": "#Drug1 may increase the central nervous system depressant and hypertensive activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Monitor blood pressure and CNS status. Dose adjustment may be required."},
    # class 55 | DrugBank 39 | Subject 1
    {"did": 39, "desc": "#Drug1 may increase the constipating activities of #Drug2.",
     "sev": Severity.LOW, "rec": "Monitor bowel function. Laxatives or stool softeners may be required."},
    # class 56 | DrugBank 28 | Subject 2
    {"did": 28, "desc": "#Drug1 may increase the dermatologic adverse activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Monitor for skin reactions (rash, photosensitivity). Patient should avoid prolonged sun exposure."},
    # class 57 | DrugBank 74 | Subject 1
    {"did": 74, "desc": "#Drug1 may increase the fluid retaining activities of #Drug2.",
     "sev": Severity.LOW, "rec": "Monitor weight, blood pressure, and signs of oedema. Sodium restriction may help."},
    # class 58 | DrugBank 51 | Subject 2
    {"did": 51, "desc": "#Drug1 may increase the hypercalcemic activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Monitor serum calcium. Symptoms include nausea, confusion, polyuria. High levels may cause cardiac arrhythmia."},
    # class 59 | DrugBank 78 | Subject 2
    {"did": 78, "desc": "#Drug1 may increase the hyperglycemic activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Monitor blood glucose regularly. Diabetic patients may require increased insulin or oral hypoglycaemic doses."},
    # class 60 | DrugBank 68 | Subject 2 → CRITICAL (severe hyperkalemia = cardiac arrest)
    {"did": 68, "desc": "#Drug1 may increase the hyperkalemic activities of #Drug2.",
     "sev": Severity.CRITICAL, "rec": "Monitor serum potassium closely. Hyperkalemia can cause fatal cardiac arrhythmia. Avoid concurrent use in renal impairment."},
    # class 61 | DrugBank 71 | Subject 2
    {"did": 71, "desc": "#Drug1 may increase the hypertensive activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Monitor blood pressure. Dose adjustment or alternative therapy may be needed."},
    # class 62 | DrugBank 24 | Subject 2
    {"did": 24, "desc": "#Drug1 may increase the hypocalcemic activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Monitor serum calcium. Symptoms include muscle cramps, tetany, seizures."},
    # class 63 | DrugBank 9 | Subject 2 → CRITICAL (severe hypoglycemia = brain damage)
    {"did": 9, "desc": "#Drug1 may increase the hypoglycemic activities of #Drug2.",
     "sev": Severity.CRITICAL, "rec": "Monitor blood glucose closely, especially on initiation. Severe hypoglycemia can cause loss of consciousness and brain damage. Reduce hypoglycaemic agent dose if needed."},
    # class 64 | DrugBank 83 | Subject 1
    {"did": 83, "desc": "#Drug1 may increase the hypokalemic activities of #Drug2.",
     "sev": Severity.LOW, "rec": "Monitor serum potassium. Supplement with potassium if levels fall below normal."},
    # class 65 | DrugBank 55 | Subject 2
    {"did": 55, "desc": "#Drug1 may increase the hyponatremic activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Monitor serum sodium. Hyponatremia can cause confusion and seizures in severe cases."},
    # class 66 | DrugBank 60 | Subject 1
    {"did": 60, "desc": "#Drug1 may increase the hypotensive activities of #Drug2.",
     "sev": Severity.LOW, "rec": "Monitor blood pressure. Risk of dizziness and falls, especially in elderly patients."},
    # class 67 | DrugBank 41 | Subject 1
    {"did": 41, "desc": "#Drug1 may increase the hypotensive and central nervous system depressant activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Monitor blood pressure and CNS status. Dose reduction and fall prevention measures are recommended."},
    # class 68 | DrugBank 34 | Subject 1
    {"did": 34, "desc": "#Drug1 may increase the immunosuppressive activities of #Drug2.",
     "sev": Severity.LOW, "rec": "Monitor for infections. Patient should avoid contact with sick individuals and receive appropriate vaccinations before therapy."},
    # class 69 | DrugBank 63 | Subject 2
    {"did": 63, "desc": "#Drug1 may increase the myelosuppressive activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Monitor full blood count regularly. Risk of infection, anaemia, and bleeding due to bone marrow suppression."},
    # class 70 | DrugBank 48 | Subject 2 → CRITICAL (rhabdomyolysis = acute kidney injury)
    {"did": 48, "desc": "#Drug1 may increase the myopathic rhabdomyolysis activities of #Drug2.",
     "sev": Severity.CRITICAL, "rec": "AVOID this combination. Rhabdomyolysis can cause acute kidney failure. Monitor CK levels and renal function. Discontinue immediately if myopathy symptoms develop."},
    # class 71 | DrugBank 27 | Subject 1
    {"did": 27, "desc": "#Drug1 may increase the neuroexcitatory activities of #Drug2.",
     "sev": Severity.LOW, "rec": "Monitor for tremors, agitation, or seizures. Dose reduction may be required."},
    # class 72 | DrugBank 21 | Subject 2
    {"did": 21, "desc": "#Drug1 may increase the neuromuscular blocking activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Inform the anaesthesiology team. Monitor for prolonged paralysis or respiratory compromise."},
    # class 73 | DrugBank 30 | Subject 1
    {"did": 30, "desc": "#Drug1 may increase the orthostatic hypotensive activities of #Drug2.",
     "sev": Severity.LOW, "rec": "Advise patient to rise slowly. Risk of falls. Monitor blood pressure in lying and standing positions."},
    # class 74 | DrugBank 1 | Subject 1
    {"did": 1, "desc": "#Drug1 may increase the photosensitizing activities of #Drug2.",
     "sev": Severity.LOW, "rec": "Advise patient to use sunscreen and avoid prolonged sun exposure."},
    # class 75 | DrugBank 20 | Subject 2 → CRITICAL (QTc → TdP → sudden death)
    {"did": 20, "desc": "#Drug1 may increase the QTc-prolonging activities of #Drug2.",
     "sev": Severity.CRITICAL, "rec": "AVOID this combination. Combined QTc prolongation significantly raises the risk of torsades de pointes and sudden cardiac death. Obtain ECG before and during therapy."},
    # class 76 | DrugBank 40 | Subject 2 → CRITICAL (respiratory depression)
    {"did": 40, "desc": "#Drug1 may increase the respiratory depressant activities of #Drug2.",
     "sev": Severity.CRITICAL, "rec": "AVOID unless absolutely necessary. Risk of life-threatening respiratory depression. Monitor oxygen saturation and respiratory rate closely. Naloxone should be available if opioids are involved."},
    # class 77 | DrugBank 32 | Subject 1
    {"did": 32, "desc": "#Drug1 may increase the sedative activities of #Drug2.",
     "sev": Severity.LOW, "rec": "Advise patient not to drive or operate machinery. Monitor sedation level."},
    # class 78 | DrugBank 64 | Subject 2 → CRITICAL (serotonin syndrome)
    {"did": 64, "desc": "#Drug1 may increase the serotonergic activities of #Drug2.",
     "sev": Severity.CRITICAL, "rec": "AVOID. Risk of serotonin syndrome (agitation, hyperthermia, tachycardia, muscle rigidity). This is life-threatening. Discontinue both drugs and seek emergency care if serotonin syndrome is suspected."},
    # class 79 | DrugBank 23 | Subject 2
    {"did": 23, "desc": "#Drug1 may increase the stimulatory activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Monitor for excessive stimulation (tachycardia, hypertension, insomnia). Dose adjustment may be required."},
    # class 80 | DrugBank 85 | Subject 1
    {"did": 85, "desc": "#Drug1 may increase the tachycardic activities of #Drug2.",
     "sev": Severity.LOW, "rec": "Monitor heart rate. Caution in patients with cardiac disease."},
    # class 81 | DrugBank 81 | Subject 2
    {"did": 81, "desc": "#Drug1 may increase the thrombogenic activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Monitor for signs of thrombosis (deep vein thrombosis, pulmonary embolism). Anticoagulation prophylaxis may be considered."},
    # class 82 | DrugBank 59 | Subject 1
    {"did": 59, "desc": "#Drug1 may increase the ulcerogenic activities of #Drug2.",
     "sev": Severity.LOW, "rec": "Consider prophylactic proton-pump inhibitor (omeprazole). Avoid alcohol. Monitor for GI symptoms."},
    # class 83 | DrugBank 19 | Subject 2
    {"did": 19, "desc": "#Drug1 may increase the vasoconstricting activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Monitor blood pressure. Avoid in patients with peripheral vascular disease."},
    # class 84 | DrugBank 38 | Subject 2
    {"did": 38, "desc": "#Drug1 may increase the vasodilatory activities of #Drug2.",
     "sev": Severity.MODERATE, "rec": "Monitor blood pressure. Risk of excessive hypotension."},
    # class 85 | DrugBank 84 | Subject 1
    {"did": 84, "desc": "#Drug1 may increase the vasopressor activities of #Drug2.",
     "sev": Severity.LOW, "rec": "Monitor blood pressure and heart rate during vasopressor use."},
]

# Severity sort order for ranking results
_SEVERITY_ORDER = {Severity.CRITICAL: 0, Severity.MODERATE: 1, Severity.LOW: 2}


class SeverityEngine:
    """Look up severity and recommendation for any predicted DDI class."""

    def __init__(self):
        self._table = _DDI_TABLE

    def get_info(self, class_id: int, drug1: str, drug2: str) -> dict:
        """
        Args:
            class_id: Model output class (0–85)
            drug1:    Name of the first drug (head)
            drug2:    Name of the second drug (tail)

        Returns:
            Dict with severity, description, recommendation, class_id
        """
        if class_id < 0 or class_id >= len(self._table):
            return {
                'class_id': class_id,
                'severity': Severity.LOW,
                'description': 'Unknown interaction type.',
                'recommendation': 'Consult a pharmacist or physician.',
                'drugbank_type_id': -1,
            }
        row = self._table[class_id]
        desc = row['desc'].replace('#Drug1', drug1).replace('#Drug2', drug2)
        rec = row['rec'].replace('#Drug1', drug1).replace('#Drug2', drug2)
        return {
            'class_id': class_id,
            'severity': row['sev'],
            'description': desc,
            'recommendation': rec,
            'drugbank_type_id': row['did'],
        }

    def severity_order(self, severity: Severity) -> int:
        return _SEVERITY_ORDER.get(severity, 99)

    @staticmethod
    def severity_badge_colour(severity: Severity) -> str:
        return {'CRITICAL': 'red', 'MODERATE': 'orange', 'LOW': 'green'}.get(severity.value, 'grey')
