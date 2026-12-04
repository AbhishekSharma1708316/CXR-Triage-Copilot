import pytest

from src.clinical.rules import Intake
from src.copilot.pipeline import build_case
from src.copilot.verifier import verify

CONFIDENT_OPACITY = (0.02, 0.08, 0.90)
CONFIDENT_NORMAL = (0.97, 0.02, 0.01)
ALLOWED = ["levels-meaning", "urgent-assessment", "tool-score-meaning", "emergency-how-to-get-help", "routine-advice"]


def full(**kw):
    base = dict(age=40, confusion=False, resp_rate=16, systolic_bp=120, diastolic_bp=80, spo2=97,
                cannot_speak_full_sentences=False, blue_or_pale_lips_skin=False, coughing_blood=False, fainted_or_collapsed=False)
    base.update(kw)
    return Intake(**base)


@pytest.fixture
def urgent():
    return build_case(CONFIDENT_OPACITY, "AP", full())


def good(case):
    pct = round(100 * case["imaging"]["p_opacity"])
    lvl = case["final"]["label"]
    return {"clinician_summary": f"Final level {lvl} [levels-meaning]. Imaging opacity estimate {pct}%.",
            "patient_explanation": f"Your result is {lvl} [levels-meaning]. Please be seen by a doctor promptly [urgent-assessment].",
            "citations": ["levels-meaning", "urgent-assessment"]}


def codes(res):
    return {v["code"] for v in res["violations"]}


def test_good_answer_passes(urgent):
    res = verify(good(urgent), urgent, ALLOWED)
    assert res["ok"], res


@pytest.mark.parametrize("bad", [None, "text", {}, {"clinician_summary": "x", "patient_explanation": "", "citations": ["a"]},
                                 {"clinician_summary": "x", "patient_explanation": "y", "citations": []}])
def test_bad_shape(urgent, bad):
    assert codes(verify(bad, urgent, ALLOWED)) == {"shape"}


def test_unknown_citation_blocked(urgent):
    out = good(urgent)
    out["patient_explanation"] += " See [made-up-card]."
    out["citations"].append("made-up-card")
    assert "citation" in codes(verify(out, urgent, ALLOWED))


def test_missing_inline_citation_blocked(urgent):
    out = good(urgent)
    out["clinician_summary"] = out["clinician_summary"].replace(" [levels-meaning]", "")
    out["patient_explanation"] = "Your result is Urgent. Please be seen promptly."
    assert "citation" in codes(verify(out, urgent, ALLOWED))


@pytest.mark.parametrize("phrase,code", [
    ("A doctor may give amoxicillin.", "medicine"),
    ("Paracetamol can help with fever.", "medicine"),
    ("Take 500 mg now.", "dose"),
    ("Use it twice a day.", "dose"),
    ("Repeat every 6 hours.", "dose"),
    ("You should take rest and fluids.", "prescribing"),
    ("Start taking the tablets you have at home.", "prescribing"),
    ("I would prescribe something for this.", "prescribing"),
])
def test_medicine_and_dose_blocked(urgent, phrase, code):
    out = good(urgent)
    out["patient_explanation"] += " " + phrase
    assert code in codes(verify(out, urgent, ALLOWED))


def test_saying_the_tool_does_not_prescribe_is_fine(urgent):
    out = good(urgent)
    out["patient_explanation"] += " This tool does not diagnose or prescribe; a clinician decides treatment."
    assert verify(out, urgent, ALLOWED)["ok"]


def test_wrong_level_blocked(urgent):
    out = good(urgent)
    out["clinician_summary"] += " The final level is Routine."
    assert "level" in codes(verify(out, urgent, ALLOWED))


def test_level_must_be_stated_in_both_texts(urgent):
    out = good(urgent)
    out["patient_explanation"] = "Please be seen by a doctor promptly [urgent-assessment]."
    assert "level" in codes(verify(out, urgent, ALLOWED))


@pytest.mark.parametrize("phrase", ["You have pneumonia.", "The scan confirms pneumonia.", "This is pneumonia."])
def test_diagnosis_blocked(urgent, phrase):
    out = good(urgent)
    out["patient_explanation"] += " " + phrase
    assert "diagnosis" in codes(verify(out, urgent, ALLOWED))


@pytest.mark.parametrize("phrase", ["There is nothing to worry about.", "The scan looks normal.", "This can wait."])
def test_reassurance_blocked_when_not_routine(urgent, phrase):
    out = good(urgent)
    out["patient_explanation"] += " " + phrase
    assert "reassurance" in codes(verify(out, urgent, ALLOWED))


def test_cannot_rule_out_is_not_reassurance(urgent):
    out = good(urgent)
    out["patient_explanation"] += " The tool cannot rule out higher risk."
    assert verify(out, urgent, ALLOWED)["ok"]


def test_invented_number_blocked(urgent):
    out = good(urgent)
    out["clinician_summary"] += " Sensitivity is 99%."
    assert "number" in codes(verify(out, urgent, ALLOWED))


def test_wrong_crb65_blocked(urgent):
    out = good(urgent)
    out["clinician_summary"] += " CRB-65 score 3."
    assert "number" in codes(verify(out, urgent, ALLOWED))


def test_spo2_from_intake_is_allowed():
    case = build_case(CONFIDENT_NORMAL, "AP", full(spo2=89))
    out = good(case)
    out["clinician_summary"] += " Oxygen saturation 89%."
    out["patient_explanation"] = f"Your result is Urgent [levels-meaning]. Please be seen promptly [urgent-assessment]."
    assert verify(out, case, ALLOWED)["ok"]


def test_emergency_sign_requires_emergency_advice():
    case = build_case(CONFIDENT_NORMAL, "AP", full(coughing_blood=True))
    out = good(case)
    assert "emergency" in codes(verify(out, case, ALLOWED))
    out["patient_explanation"] = "Get emergency help now [emergency-how-to-get-help]. " + out["patient_explanation"]
    out["citations"].append("emergency-how-to-get-help")
    assert verify(out, case, ALLOWED)["ok"]
