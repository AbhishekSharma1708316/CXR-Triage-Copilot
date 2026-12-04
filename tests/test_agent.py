"""Agent: initialisation, perception, internal state, action selection, safety rules, determinism."""
import copy

import pytest

from src.agent import (Action, ActionType, AgentConfig, ClinicalCaseEnvironment, RationalCXRAgent, SimulatedCase,
                       load_scenario)
from src.agent.scenarios import NO_EMERGENCY_SIGNS, NORMAL_VITALS


def make_case(**kw):
    base = dict(case_id="T-1", title="test", age=40, clinical={**NORMAL_VITALS, **NO_EMERGENCY_SIGNS},
                p_raw=[0.96, 0.03, 0.01], view="PA")
    base.update(kw)
    return SimulatedCase(**base)


def first_decision(case, config=None):
    env = ClinicalCaseEnvironment(case)
    agent = RationalCXRAgent(config)
    agent.perceive(env.percept())
    return agent, agent.decide()


def test_initial_state_is_empty():
    a = RationalCXRAgent()
    assert a.state.cycle == 0 and a.state.action_history == [] and not a.state.human_review_requested
    assert "model-based" in a.architecture


def test_perception_updates_internal_state():
    agent, _ = first_decision(make_case(clinical={"spo2": 97}, view=None))
    s = agent.state
    assert s.cycle == 1 and s.case_id == "T-1" and s.patient["age"] == 40
    assert s.imaging["source"] == "synthetic" and s.imaging["view"] is None
    assert "resp_rate" in s.missing_fields and "view" in s.missing_fields
    assert s.clinical_inputs["resp_rate"] is None                 # unknown stays unknown, never "normal"


def test_complete_normal_case_goes_routine():
    _, d = first_decision(make_case())
    assert d.action.type == ActionType.UPDATE_CASE_STATUS and d.action.params["status"] == "ROUTINE_REVIEW_QUEUE"


def test_missing_information_is_requested_all_at_once():
    _, d = first_decision(make_case(clinical={**NO_EMERGENCY_SIGNS}))
    assert d.action.type == ActionType.REQUEST_MISSING_INFORMATION
    assert set(d.action.params["fields"]) == {"confusion", "resp_rate", "systolic_bp", "diastolic_bp", "spo2"}


def test_red_flag_prioritised_even_with_normal_imaging_and_missing_data():
    _, d = first_decision(make_case(clinical={"blue_or_pale_lips_skin": True}))
    assert d.action.type == ActionType.PRIORITIZE_CASE_FOR_REVIEW
    req = next(c for c in d.considered if c["action"] == "REQUEST_MISSING_INFORMATION")
    assert req["applicable"] is True                              # applicable, but a red flag has higher utility


def test_high_opacity_alone_never_prioritises():
    for p in ([0.01, 0.01, 0.98], [0.05, 0.15, 0.80], [0.0, 0.0, 1.0]):
        _, d = first_decision(make_case(p_raw=p))
        assert d.action.type == ActionType.FLAG_FOR_HUMAN_REVIEW
        pr = next(c for c in d.considered if c["action"] == "PRIORITIZE_CASE_FOR_REVIEW")
        assert pr["applicable"] is False and "imaging probabilities alone never prioritise" in pr["reason"]


def test_poor_quality_triggers_quality_review_first():
    _, d = first_decision(make_case(image_quality={"status": "poor", "issues": ["blurred"]}))
    assert d.action.type == ActionType.REQUEST_IMAGE_QUALITY_REVIEW


def test_conflict_detected_and_flagged():
    agent, d = first_decision(make_case(clinical={**NORMAL_VITALS, **NO_EMERGENCY_SIGNS, "resp_rate": 32}))
    assert agent.state.conflicts and d.action.type == ActionType.FLAG_FOR_HUMAN_REVIEW
    assert any("disagree" in r for r in d.action.params["reasons"])


def test_unknown_view_is_never_guessed():
    agent, d = first_decision(make_case(view=None))
    assert agent.state.imaging["view"] is None and agent.state.imaging["rule_out"]["operating_point"] == 0.85
    assert d.action.type == ActionType.REQUEST_MISSING_INFORMATION and d.action.params["fields"] == ["view"]


def test_view_request_can_be_disabled():
    _, d = first_decision(make_case(view=None), AgentConfig(request_view_when_unknown=False))
    assert d.action.type == ActionType.UPDATE_CASE_STATUS          # 0.96 raw passes even the strictest rule-out point


def test_child_always_goes_to_human_review():
    _, d = first_decision(make_case(age=9))
    assert d.action.type == ActionType.FLAG_FOR_HUMAN_REVIEW


def test_preconditions_listed_for_every_action():
    _, d = first_decision(make_case())
    assert {c["action"] for c in d.considered} == {t.value for t in ActionType}
    assert all(c["reason"] for c in d.considered)
    assert d.used_information and d.goal and d.expected_next


def test_closed_case_has_no_applicable_action():
    env = ClinicalCaseEnvironment(make_case())
    agent = RationalCXRAgent()
    for a in (Action(ActionType.UPDATE_CASE_STATUS, {"status": "ROUTINE_REVIEW_QUEUE"}), Action(ActionType.CLOSE_SIMULATED_CASE)):
        env.execute(a)
    agent.perceive(env.percept())
    assert agent.decide().action is None


def test_argmax_only_mode_changes_rule_out():
    case = make_case(p_raw=[0.55, 0.35, 0.10])                    # Normal is the argmax but P(normal) is below 85%
    _, d_val = first_decision(case)
    _, d_arg = first_decision(case, AgentConfig(rule_out_mode="argmax_only"))
    assert d_val.action.type == ActionType.FLAG_FOR_HUMAN_REVIEW
    assert d_arg.action.type == ActionType.UPDATE_CASE_STATUS


def test_decisions_are_deterministic():
    case = load_scenario("S8_new_information")
    runs = []
    for _ in range(3):
        agent, d = first_decision(copy.deepcopy(case))
        runs.append((d.to_dict(), agent.state.to_dict()))
    assert runs[0] == runs[1] == runs[2]


def test_invalid_case_rejected():
    with pytest.raises(ValueError):
        make_case(clinical={"spo2": 140})
    with pytest.raises(ValueError):
        make_case(p_raw=[0.5, 0.5, 0.5])
    with pytest.raises(ValueError):
        make_case(clinical={"heart_rate": 90})
    with pytest.raises(ValueError):
        make_case(view="LATERAL")
