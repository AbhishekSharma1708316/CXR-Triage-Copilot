"""Smoke test of the Streamlit demo, run headless with Streamlit's AppTest."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402


def button(at, label):
    return next(b for b in at.button if b.label == label)


@pytest.fixture()
def app(monkeypatch):
    monkeypatch.setenv("CXR_WEIGHTS", "does-not-exist.pt")             # fast: no model loading
    monkeypatch.setenv("CXR_USE_LLM", "0")
    return AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "demo.py"), default_timeout=120).run()


def test_demo_loads_with_all_tabs(app):
    assert not app.exception
    assert [t.label for t in app.tabs] == ["Overview", "PEAS", "Agent simulation", "Real X-ray + agent", "Scenario benchmark"]


def test_demo_step_and_run_scenario(app):
    app.session_state["scenario_choice"] = "S8_new_information"
    app.run()
    button(app, "Start / Reset").click().run()
    button(app, "Step").click().run()
    assert not app.exception
    assert any(m.value.startswith("### Cycle 1") for m in app.markdown)
    button(app, "Run to end").click().run()
    assert not app.exception
    assert any("Terminated" in s.value for s in app.success)
    assert app.session_state["sim"].result()["performance"]["final_disposition"] == "PRIORITIZED_FOR_REVIEW"


def test_demo_custom_case_and_benchmark(app):
    app.session_state["scenario_choice"] = "custom"
    app.run()
    button(app, "Run to end").click().run()
    assert not app.exception and app.session_state["sim"].done
    button(app, "Run all scenarios").click().run()
    assert not app.exception
