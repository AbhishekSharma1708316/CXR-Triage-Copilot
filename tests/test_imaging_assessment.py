"""Imaging is evidence: calibrated probabilities, predominant pattern, rule-out check, quality screen, source labels."""
import numpy as np
import pytest

from src.imaging.assessment import assess_imaging, assess_quality, rule_out_operating_point
from src.imaging.policy import calibrate


def test_output_fields_and_source_labels():
    r = assess_imaging([0.2, 0.3, 0.5], "pa", source="synthetic")
    assert r["view"] == "PA" and r["source"] == "synthetic" and "SIMULATED" in r["source_label"]
    assert abs(r["p_normal"] + r["p_not_normal"] + r["p_opacity"] - 1) < 1e-3
    assert r["predicted_class"] in ("Normal", "No Lung Opacity / Not Normal", "Lung Opacity")
    m = assess_imaging([0.2, 0.3, 0.5], None, source="model")
    assert "DenseNet121" in m["source_label"] and "SIMULATED" not in m["source_label"]


def test_bad_source_or_mode_rejected():
    with pytest.raises(ValueError):
        assess_imaging([0.2, 0.3, 0.5], source="guess")
    with pytest.raises(ValueError):
        assess_imaging([0.2, 0.3, 0.5], rule_out_mode="threshold")


def test_predicted_class_is_argmax_of_calibrated_probabilities():
    rng = np.random.default_rng(1)
    for _ in range(200):
        p = rng.dirichlet([1, 1, 1])
        r = assess_imaging(p)
        assert r["predicted_class_index"] == int(np.argmax(calibrate(p)))


def test_unknown_view_uses_strictest_rule_out_point_and_is_not_guessed():
    assert rule_out_operating_point(None) == max(rule_out_operating_point("AP"), rule_out_operating_point("PA"))
    r = assess_imaging([0.80, 0.15, 0.05], None)
    assert r["view"] is None and not r["view_known"] and not r["rule_out"]["supported"]
    assert assess_imaging([0.80, 0.15, 0.05], "AP")["rule_out"]["supported"]


def test_no_urgency_field_in_imaging_evidence():
    r = assess_imaging([0.0, 0.0, 1.0], "AP")
    assert "level" not in r and "label" not in r and "t_urgent" not in r


def test_quality_screen():
    good = np.clip(np.random.default_rng(0).normal(120, 50, (256, 256)), 0, 255).astype(np.uint8)
    assert assess_quality(good)["status"] == "adequate"
    blank = np.full((256, 256), 3, np.uint8)
    q = assess_quality(blank)
    assert q["status"] == "poor" and len(q["issues"]) >= 2 and "not validated" in q["method"]
