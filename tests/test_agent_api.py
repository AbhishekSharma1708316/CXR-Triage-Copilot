"""v2 agent endpoints (the v1 endpoints keep their own tests in test_api.py)."""
import json

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from app.api import create_app  # noqa: E402
from src.agent.scenarios import SCENARIOS, scenario_dict  # noqa: E402
from src.copilot.pipeline import Copilot  # noqa: E402


class StubImaging:
    def analyse(self, data, filename=""):
        return {"p_raw": [0.02, 0.08, 0.90], "image_256": np.full((256, 256), 120, np.uint8),
                "cam": np.ones((256, 256), np.float32), "view": None, "format": "image", "warnings": ["stub"],
                "quality": {"status": "adequate", "issues": [], "method": "stub"}}


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(Copilot(imaging_model=StubImaging()))) as c:
        yield c


@pytest.fixture(scope="module")
def client_no_model():
    with TestClient(create_app(Copilot())) as c:
        yield c


def test_peas_and_scenarios(client):
    peas = client.get("/v2/agent/peas").json()
    assert {"performance_measure", "environment", "actuators", "sensors"} <= set(peas)
    sc = client.get("/v2/agent/scenarios").json()
    assert len(sc["scenarios"]) == len(SCENARIOS) and "SIMULATED" in sc["note"]
    assert client.get("/v2/agent/scenarios/S5_red_flags").json()["case_id"] == "SIM-005"
    assert client.get("/v2/agent/scenarios/nope").status_code == 404


@pytest.mark.parametrize("sid", list(SCENARIOS))
def test_simulate_every_scenario(client, sid):
    r = client.post("/v2/agent/simulate", json={"scenario_id": sid})
    assert r.status_code == 200
    j = r.json()
    assert j["simulation"]["performance"]["final_disposition"] == SCENARIOS[sid]["expected_disposition"]
    assert j["simulation"]["imaging_source"] == "synthetic" and j["report"]["simulated"]
    assert j["report"]["explanation"]["citations"] and j["report"]["explanation_source"] == "template"
    assert j["simulation"]["timeline"][0]["cycle"] == 1


def test_simulate_custom_case_and_settings(client):
    case = scenario_dict("S3_missing_information")
    case["clinical"]["coughing_blood"] = True
    j = client.post("/v2/agent/simulate", json={"case": case, "response_delay": 2, "max_cycles": 6}).json()
    assert j["simulation"]["actions"][0].startswith("PRIORITIZE_CASE_FOR_REVIEW")
    assert j["report"]["priority_label"] == "Urgent"


@pytest.mark.parametrize("body", [{}, {"scenario_id": "unknown"}, {"case": {"case_id": "x"}},
                                  {"scenario_id": "S1_normal", "max_cycles": 0}])
def test_simulate_bad_input_is_422(client, body):
    assert client.post("/v2/agent/simulate", json=body).status_code == 422


def test_simulate_image_uses_real_model_output(client):
    ok, png = cv2.imencode(".png", np.full((300, 300), 128, np.uint8))
    case = scenario_dict("S1_normal")
    r = client.post("/v2/agent/simulate-image", files={"file": ("x.png", png.tobytes(), "image/png")},
                    data={"case": json.dumps(case), "view": "PA"})
    assert r.status_code == 200, r.text
    j = r.json()
    sim = j["simulation"]
    assert sim["imaging_source"] == "model" and sim["final_agent_state"]["imaging"]["p_raw"] == [0.02, 0.08, 0.9]
    assert "PRIORITIZE" not in " ".join(sim["actions"])                # high opacity alone never prioritises
    assert j["report"]["heatmap_png_base64"]                           # opacity pattern -> Grad-CAM shown


def test_simulate_image_without_model_is_503(client_no_model):
    ok, png = cv2.imencode(".png", np.full((300, 300), 128, np.uint8))
    r = client_no_model.post("/v2/agent/simulate-image", files={"file": ("x.png", png.tobytes(), "image/png")},
                             data={"case": json.dumps(scenario_dict("S1_normal"))})
    assert r.status_code == 503


def test_report_has_plain_language_steps(client):
    j = client.post("/v2/agent/simulate", json={"scenario_id": "S8_new_information"}).json()
    steps = j["report"]["plain_steps"]
    assert steps[0].startswith("Asked the care team for missing details") and "oxygen level" in steps[0]
    assert any("front of the doctor's list" in s for s in steps) and steps[-1] == "Handed the case over and closed it."


def test_build_copilot_uses_groq_when_key_set(monkeypatch):
    pytest.importorskip("groq")
    from app.api import build_copilot
    monkeypatch.setenv("CXR_WEIGHTS", "does-not-exist.pt")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_dummy_for_test")
    monkeypatch.delenv("CXR_USE_LLM", raising=False)
    assert build_copilot().llm.name.startswith("groq:")
    monkeypatch.setenv("CXR_USE_LLM", "0")
    assert build_copilot().llm is None
    monkeypatch.delenv("GROQ_API_KEY")
    monkeypatch.delenv("CXR_USE_LLM")
    assert build_copilot().llm is None
