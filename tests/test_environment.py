"""Environment: actions have real effects, preconditions are enforced, responses arrive over time."""
from src.agent import Action, ActionType, ClinicalCaseEnvironment, EnvironmentConfig, SimulatedCase
from src.agent.case import UNAVAILABLE
from src.agent.scenarios import NO_EMERGENCY_SIGNS


def env_for(**kw):
    base = dict(case_id="E-1", title="t", age=50, clinical={**NO_EMERGENCY_SIGNS},
                hidden={"confusion": False, "resp_rate": 18, "systolic_bp": 120, "diastolic_bp": 80, "spo2": UNAVAILABLE},
                p_raw=[0.9, 0.08, 0.02], view="PA")
    base.update(kw)
    return ClinicalCaseEnvironment(SimulatedCase(**base))


def test_request_changes_status_and_answer_arrives_after_wait():
    env = env_for()
    fb = env.execute(Action(ActionType.REQUEST_MISSING_INFORMATION, {"fields": ["resp_rate", "spo2"]}))
    assert fb["ok"] and env.status.value == "AWAITING_INFORMATION" and env.pending
    assert env.percept()["clinical"]["resp_rate"] is None            # not yet answered
    fb = env.execute(Action(ActionType.WAIT_FOR_NEW_INFORMATION))
    p = env.percept()
    assert p["clinical"]["resp_rate"] == 18 and "spo2" in p["unavailable_fields"]
    assert p["new_information"] == ["resp_rate"] and p["status"] == "IN_ASSESSMENT" and not env.pending
    assert any("could not be obtained" in r for r in fb["responses"])


def test_response_delay_is_configurable():
    env = ClinicalCaseEnvironment(env_for().case, EnvironmentConfig(response_delay=3))
    env.execute(Action(ActionType.REQUEST_MISSING_INFORMATION, {"fields": ["resp_rate"]}))
    for _ in range(2):
        env.execute(Action(ActionType.WAIT_FOR_NEW_INFORMATION))
        assert env.record["resp_rate"] is None
    env.execute(Action(ActionType.WAIT_FOR_NEW_INFORMATION))
    assert env.record["resp_rate"] == 18


def test_invalid_actions_are_rejected_without_effect():
    env = env_for()
    before = env.snapshot()
    for a in (Action(ActionType.WAIT_FOR_NEW_INFORMATION), Action(ActionType.CLOSE_SIMULATED_CASE),
              Action(ActionType.REQUEST_IMAGE_QUALITY_REVIEW),
              Action(ActionType.REQUEST_MISSING_INFORMATION, {"fields": ["age"]}),
              Action(ActionType.UPDATE_CASE_STATUS, {"status": "CLOSED"})):
        assert env.execute(a)["ok"] is False
    after = env.snapshot()
    assert {k: v for k, v in after.items() if k != "time"} == {k: v for k, v in before.items() if k != "time"}


def test_prioritise_moves_case_up_the_queue():
    env = env_for()
    env.execute(Action(ActionType.FLAG_FOR_HUMAN_REVIEW, {"reasons": ["x"]}))
    flagged_pos = env.queue_position()
    env2 = env_for()
    env2.execute(Action(ActionType.PRIORITIZE_CASE_FOR_REVIEW, {"reasons": ["Red flag: x"]}))
    assert env2.queue_position() < flagged_pos and env2.priority == "high" and env2.human_review_requested
    assert env2.execute(Action(ActionType.PRIORITIZE_CASE_FOR_REVIEW, {"reasons": ["again"]}))["ok"] is False


def test_routine_blocked_after_review_request():
    env = env_for()
    env.execute(Action(ActionType.FLAG_FOR_HUMAN_REVIEW, {"reasons": ["x"]}))
    assert env.execute(Action(ActionType.UPDATE_CASE_STATUS, {"status": "ROUTINE_REVIEW_QUEUE"}))["ok"] is False


def test_quality_review_with_repeat_replaces_imaging():
    env = env_for(image_quality={"status": "poor", "issues": ["dark"]},
                  quality_review_outcome={"repeat_acquired": True, "p_raw": [0.1, 0.2, 0.7], "view": "AP", "note": "repeat"})
    env.execute(Action(ActionType.REQUEST_IMAGE_QUALITY_REVIEW))
    assert env.status.value == "AWAITING_IMAGE_QUALITY_REVIEW"
    env.execute(Action(ActionType.WAIT_FOR_NEW_INFORMATION))
    p = env.percept()
    assert p["imaging"]["p_raw"] == [0.1, 0.2, 0.7] and p["imaging"]["quality"]["status"] == "adequate"
    assert p["imaging"]["source"] == "synthetic" and p["quality_review"]["outcome"] == "repeat_acquired"


def test_quality_review_without_repeat_keeps_poor_image():
    env = env_for(image_quality={"status": "poor", "issues": ["dark"]})
    env.execute(Action(ActionType.REQUEST_IMAGE_QUALITY_REVIEW))
    env.execute(Action(ActionType.WAIT_FOR_NEW_INFORMATION))
    p = env.percept()
    assert p["imaging"]["quality"]["status"] == "poor" and p["quality_review"]["outcome"] == "quality_confirmed_poor"


def test_view_request_unavailable_keeps_view_unknown():
    env = env_for(view=None, view_on_request=None)
    env.execute(Action(ActionType.REQUEST_MISSING_INFORMATION, {"fields": ["view"]}))
    env.execute(Action(ActionType.WAIT_FOR_NEW_INFORMATION))
    p = env.percept()
    assert p["imaging"]["view"] is None and "view" in p["unavailable_fields"]


def test_close_requires_disposition_and_is_terminal():
    env = env_for()
    assert env.execute(Action(ActionType.CLOSE_SIMULATED_CASE))["ok"] is False
    env.execute(Action(ActionType.FLAG_FOR_HUMAN_REVIEW, {"reasons": ["x"]}))
    assert env.execute(Action(ActionType.CLOSE_SIMULATED_CASE))["ok"] and env.is_terminal()
    assert env.execute(Action(ActionType.FLAG_FOR_HUMAN_REVIEW))["ok"] is False


def test_percept_hides_ground_truth():
    p = env_for().percept()
    assert "hidden" not in p and p["clinical"]["resp_rate"] is None and p["synthetic_case"] is True
