"""Predefined, editable SIMULATED scenarios. All patients, vital signs and model outputs here are synthetic.

Each scenario is a plain dict (see SimulatedCase), so the UI can show it as editable JSON and the API can accept it.
`expected_disposition` is the scenario author's expectation under the documented demonstration policy; the performance
measure compares the agent's final disposition with it.
"""
from __future__ import annotations

import copy

from src.agent.case import UNAVAILABLE, SimulatedCase

NO_EMERGENCY_SIGNS = {"cannot_speak_full_sentences": False, "blue_or_pale_lips_skin": False,
                      "coughing_blood": False, "fainted_or_collapsed": False}
NORMAL_VITALS = {"confusion": False, "resp_rate": 16, "systolic_bp": 124, "diastolic_bp": 78, "spo2": 98}

SCENARIOS: dict[str, dict] = {
    "S1_normal": dict(
        case_id="SIM-001", title="1. Normal simulated case",
        description="Normal-predominant imaging, PA view, adequate quality, all clinical information available, no red flags.",
        age=34, symptoms=["mild cough"],
        clinical={**NORMAL_VITALS, **NO_EMERGENCY_SIGNS},
        p_raw=[0.96, 0.03, 0.01], view="PA",
        expected_disposition="ROUTINE_REVIEW_QUEUE",
        expected_behaviour="Everything required is known and consistent, so the agent routes the case to the routine "
                           "reporting queue and closes it (2 cycles)."),
    "S2_imaging_concern": dict(
        case_id="SIM-002", title="2. Imaging concern without clinical red flags",
        description="Lung Opacity-predominant imaging (AP). Clinical data complete; no red flags; CRB-65 = 0.",
        age=52, symptoms=["cough", "fever"],
        clinical={"confusion": False, "resp_rate": 22, "systolic_bp": 128, "diastolic_bp": 82, "spo2": 95, **NO_EMERGENCY_SIGNS},
        p_raw=[0.04, 0.16, 0.80], view="AP",
        expected_disposition="FLAGGED_FOR_REVIEW",
        expected_behaviour="The imaging finding needs a radiologist, but no sourced clinical rule indicates urgency, so the "
                           "agent flags for human review at STANDARD priority. It does not call the case urgent just "
                           "because P(opacity) is high."),
    "S3_missing_information": dict(
        case_id="SIM-003", title="3. Missing information",
        description="Normal-predominant imaging, but respiratory rate, blood pressure, SpO2 and confusion were not recorded.",
        age=41, symptoms=["cough"],
        clinical={**NO_EMERGENCY_SIGNS},
        hidden={"confusion": False, "resp_rate": 18, "systolic_bp": 118, "diastolic_bp": 76, "spo2": 97},
        p_raw=[0.95, 0.04, 0.01], view="PA",
        expected_disposition="ROUTINE_REVIEW_QUEUE",
        expected_behaviour="Agent requests the missing items, waits, receives normal values, re-assesses and only then "
                           "routes to routine."),
    "S4_poor_quality": dict(
        case_id="SIM-004", title="4. Poor-quality X-ray",
        description="The image-quality screen reports an under-exposed, low-contrast film.",
        age=60, symptoms=["breathlessness on exertion"],
        clinical={"confusion": False, "resp_rate": 20, "systolic_bp": 132, "diastolic_bp": 84, "spo2": 95, **NO_EMERGENCY_SIGNS},
        p_raw=[0.70, 0.22, 0.08], view="AP",
        image_quality={"status": "poor", "issues": ["under-exposed film", "very low contrast"]},
        quality_review_outcome={"repeat_acquired": True, "p_raw": [0.20, 0.62, 0.18], "view": "AP",
                                "note": "Under-exposure confirmed; repeat AP film acquired with adequate quality."},
        expected_disposition="FLAGGED_FOR_REVIEW",
        expected_behaviour="Agent requests an image-quality review, waits, perceives the repeat image (new SIMULATED output, "
                           "now Not-Normal-predominant), and flags it for human review."),
    "S5_red_flags": dict(
        case_id="SIM-005", title="5. Clinical red flags with a normal-looking X-ray",
        description="Imaging is Normal-predominant, but the patient cannot speak in full sentences and SpO2 is 89%.",
        age=58, symptoms=["sudden breathlessness"],
        clinical={"spo2": 89, "cannot_speak_full_sentences": True},
        hidden={"confusion": False, "resp_rate": 28, "systolic_bp": 110, "diastolic_bp": 70},
        p_raw=[0.94, 0.05, 0.01], view="PA",
        expected_disposition="PRIORITIZED_FOR_REVIEW",
        expected_behaviour="Red flags override the reassuring imaging: the agent prioritises immediately. It does NOT spend "
                           "cycles requesting the other missing values, because they cannot lower the priority."),
    "S6_conflict": dict(
        case_id="SIM-006", title="6. Conflicting imaging and clinical information",
        description="Imaging is Normal-predominant (rule-out supported), but respiratory rate is 32/min (CRB-65 = 1).",
        age=45, symptoms=["fever", "productive cough"],
        clinical={"confusion": False, "resp_rate": 32, "systolic_bp": 122, "diastolic_bp": 76, "spo2": 94, **NO_EMERGENCY_SIGNS},
        p_raw=[0.95, 0.04, 0.01], view="PA",
        expected_disposition="FLAGGED_FOR_REVIEW",
        expected_behaviour="Agent detects the disagreement, makes no diagnosis, and flags the case for human review with "
                           "the conflict as the reason."),
    "S7_unknown_view": dict(
        case_id="SIM-007", title="7. Unknown X-ray view",
        description="View missing from the metadata. Imaging leans Normal (would pass the AP rule-out point, not the "
                    "strictest one).",
        age=38, symptoms=["cough"],
        clinical={**NORMAL_VITALS, **NO_EMERGENCY_SIGNS},
        p_raw=[0.80, 0.15, 0.05], view=None, view_on_request=None,
        expected_disposition="FLAGGED_FOR_REVIEW",
        expected_behaviour="Agent asks for the view once. The radiographer cannot confirm it, so the agent keeps it UNKNOWN "
                           "(never guesses AP/PA), applies the strictest rule-out point, which is not met, and flags for review."),
    "S8_new_information": dict(
        case_id="SIM-008", title="8. New information changes the decision",
        description="Initially looks routine (normal imaging, no reported red flags) but SpO2 and respiratory rate are missing.",
        age=67, symptoms=["cough", "feeling unwell"],
        clinical={"confusion": False, "systolic_bp": 126, "diastolic_bp": 80, **NO_EMERGENCY_SIGNS},
        hidden={"spo2": 88, "resp_rate": 31},
        p_raw=[0.93, 0.05, 0.02], view="PA",
        expected_disposition="PRIORITIZED_FOR_REVIEW",
        expected_behaviour="Agent requests SpO2 and respiratory rate. The answers (SpO2 88%, RR 31) reveal a red flag and "
                           "CRB-65 = 2, so the agent changes course and prioritises the case."),
    "S9_info_unavailable": dict(
        case_id="SIM-009", title="9. Information cannot be obtained",
        description="Normal-predominant imaging; blood pressure was never measured and cannot be obtained.",
        age=29, symptoms=["cough"],
        clinical={"confusion": False, "resp_rate": 15, "spo2": 98, **NO_EMERGENCY_SIGNS},
        hidden={"systolic_bp": UNAVAILABLE, "diastolic_bp": UNAVAILABLE},
        p_raw=[0.96, 0.03, 0.01], view="PA",
        expected_disposition="FLAGGED_FOR_REVIEW",
        expected_behaviour="The environment answers that BP is unavailable. Unknown is never normal, so the agent cannot "
                           "confirm routine and flags for human review instead."),
}


def list_scenarios() -> list[dict]:
    return [{"id": k, "title": v["title"], "description": v["description"],
             "expected_disposition": v.get("expected_disposition")} for k, v in SCENARIOS.items()]


def scenario_dict(scenario_id: str) -> dict:
    if scenario_id not in SCENARIOS:
        raise KeyError(f"unknown scenario {scenario_id!r}; choose from {sorted(SCENARIOS)}")
    return copy.deepcopy(SCENARIOS[scenario_id])


def load_scenario(scenario_id: str) -> SimulatedCase:
    return SimulatedCase.from_dict(scenario_dict(scenario_id))
