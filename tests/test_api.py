import json

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from app.api import create_app  # noqa: E402
from src.copilot.pipeline import Copilot  # noqa: E402


class StubImaging:
    def analyse(self, data, filename=""):
        return {"p_raw": [0.02, 0.08, 0.90], "image_256": np.zeros((256, 256), np.uint8),
                "cam": np.ones((256, 256), np.float32), "view": None, "format": "image", "warnings": ["stub"]}


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(Copilot(imaging_model=StubImaging()))) as c:
        yield c


@pytest.fixture(scope="module")
def client_no_model():
    with TestClient(create_app(Copilot())) as c:
        yield c


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["imaging_model_loaded"] and r["explainer"] == "template"


def test_assess_probs(client):
    body = {"p_raw": [0.97, 0.02, 0.01], "view": "AP", "intake": {"age": 40}, "question": "what does this mean?"}
    r = client.post("/v1/assess-probs", json=body)
    assert r.status_code == 200
    j = r.json()
    assert j["final"]["label"] == "Review soon" and j["final"]["floored_for_incomplete_intake"]   # unknown is never normal
    assert j["explanation"]["citations"] and "disclaimer" in j


@pytest.mark.parametrize("body", [
    {"p_raw": [0.5, 0.5], "intake": {"age": 40}},                       # wrong length
    {"p_raw": [0.5, 0.5, 0.5], "intake": {"age": 40}},                  # does not sum to 1
    {"p_raw": [0.9, 0.05, 0.05], "intake": {"age": 400}},               # impossible age
    {"p_raw": [0.9, 0.05, 0.05], "intake": {"age": 40, "spo2": 140}},   # impossible SpO2 (checked by Intake)
    {"p_raw": [0.9, 0.05, 0.05], "view": "LATERAL", "intake": {"age": 40}},
])
def test_bad_input_is_422(client, body):
    assert client.post("/v1/assess-probs", json=body).status_code == 422


def test_assess_upload(client):
    ok, png = cv2.imencode(".png", np.full((300, 300), 128, np.uint8))
    r = client.post("/v1/assess", files={"file": ("x.png", png.tobytes(), "image/png")},
                    data={"intake": json.dumps({"age": 50, "coughing_blood": True})})
    assert r.status_code == 200
    j = r.json()
    assert j["final"]["label"] == "Urgent" and j["heatmap_png_base64"] and "stub" in j["warnings"]


def test_assess_bad_intake_json(client):
    r = client.post("/v1/assess", files={"file": ("x.png", b"123", "image/png")}, data={"intake": "{not json"})
    assert r.status_code == 422


def test_upload_without_model_is_503(client_no_model):
    r = client_no_model.post("/v1/assess", files={"file": ("x.png", b"123", "image/png")}, data={"intake": '{"age": 40}'})
    assert r.status_code == 503
