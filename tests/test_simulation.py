"""The loop: repeated cycles, terminal states, cycle limit, no infinite loops, no repeats, scenario behaviour."""
import json

import numpy as np
import pytest

from src.agent import SCENARIOS, Simulation, SimulatedCase, SimulationConfig, load_scenario, run_case
from src.agent.case import CLINICAL_FIELDS, UNAVAILABLE
from src.agent.config import AgentConfig, EnvironmentConfig

EXPECTED_ACTIONS = {
    "S1_normal": ["UPDATE_CASE_STATUS", "CLOSE_SIMULATED_CASE"],
    "S2_imaging_concern": ["FLAG_FOR_HUMAN_REVIEW", "CLOSE_SIMULATED_CASE"],
    "S3_missing_information": ["REQUEST_MISSING_INFORMATION", "WAIT_FOR_NEW_INFORMATION", "UPDATE_CASE_STATUS",
                               "CLOSE_SIMULATED_CASE"],
    "S4_poor_quality": ["REQUEST_IMAGE_QUALITY_REVIEW", "WAIT_FOR_NEW_INFORMATION", "FLAG_FOR_HUMAN_REVIEW",
                        "CLOSE_SIMULATED_CASE"],
    "S5_red_flags": ["PRIORITIZE_CASE_FOR_REVIEW", "CLOSE_SIMULATED_CASE"],
    "S6_conflict": ["FLAG_FOR_HUMAN_REVIEW", "CLOSE_SIMULATED_CASE"],
    "S7_unknown_view": ["REQUEST_MISSING_INFORMATION", "WAIT_FOR_NEW_INFORMATION", "FLAG_FOR_HUMAN_REVIEW",
                        "CLOSE_SIMULATED_CASE"],
    "S8_new_information": ["REQUEST_MISSING_INFORMATION", "WAIT_FOR_NEW_INFORMATION", "PRIORITIZE_CASE_FOR_REVIEW",
                           "CLOSE_SIMULATED_CASE"],
    "S9_info_unavailable": ["REQUEST_MISSING_INFORMATION", "WAIT_FOR_NEW_INFORMATION", "FLAG_FOR_HUMAN_REVIEW",
                            "CLOSE_SIMULATED_CASE"],
}


@pytest.mark.parametrize("sid", list(SCENARIOS))
def test_every_scenario_behaves_as_documented(sid):
    r = run_case(load_scenario(sid))
    assert [a.split("(")[0] for a in r["actions"]] == EXPECTED_ACTIONS[sid]
    p = r["performance"]
    assert p["final_disposition"] == SCENARIOS[sid]["expected_disposition"]
    assert p["safety_respected"], p["safety_violations"]
    assert r["final_state"]["status"] == "CLOSED" and r["done"]
    json.dumps(r)                                                   # everything is JSON serialisable


def test_new_information_changes_the_decision():
    r = run_case(load_scenario("S8_new_information"))
    c1, c3 = r["records"][0], r["records"][2]
    assert c1["state"]["clinical_urgent_reasons"] == []              # looked fine at first
    assert c3["percept"]["new_information"] == ["resp_rate", "spo2"] # environment changed ...
    assert c3["percept"]["clinical"]["spo2"] == 88                   # ... the agent perceived it ...
    assert c3["decision"]["action"]["type"] == "PRIORITIZE_CASE_FOR_REVIEW"   # ... and changed course


def test_each_action_changes_the_environment_and_next_percept_sees_it():
    r = run_case(load_scenario("S3_missing_information"))
    for prev, nxt in zip(r["records"], r["records"][1:]):
        assert prev["changes"], prev["decision"]["action_text"]
        assert nxt["percept"]["status"] == prev["env_after"]["status"]
        assert nxt["percept"]["time"] == prev["env_after"]["time"]


def test_step_by_step_equals_run():
    a = Simulation(load_scenario("S4_poor_quality"))
    while a.step() is not None:
        pass
    b = run_case(load_scenario("S4_poor_quality"))
    assert a.result()["timeline"] == b["timeline"]
    assert a.step() is None                                          # stepping a finished simulation does nothing


def test_reset_restores_initial_state():
    sim = Simulation(load_scenario("S3_missing_information"))
    first = sim.run()["timeline"]
    sim.reset()
    assert sim.cycle == 0 and not sim.done and sim.env.status.value == "NEW"
    assert sim.run()["timeline"] == first


def test_runs_are_reproducible():
    results = [json.dumps(run_case(load_scenario(s))["records"], sort_keys=True) for s in SCENARIOS for _ in range(2)]
    assert all(results[i] == results[i + 1] for i in range(0, len(results), 2))


def test_max_cycles_stops_the_loop():
    r = run_case(load_scenario("S3_missing_information"), SimulationConfig(max_cycles=2))
    assert r["cycles"] == 2 and "maximum" in r["termination_reason"]
    assert not r["performance"]["safety_respected"]


def test_agent_gives_up_waiting_and_escalates():
    case = load_scenario("S3_missing_information")
    case.response_delay = 50                                         # the ward never answers in time
    r = run_case(case, SimulationConfig(max_cycles=12, agent=AgentConfig(max_consecutive_waits=2)))
    acts = [a.split("(")[0] for a in r["actions"]]
    assert acts == ["REQUEST_MISSING_INFORMATION", "WAIT_FOR_NEW_INFORMATION", "WAIT_FOR_NEW_INFORMATION",
                    "FLAG_FOR_HUMAN_REVIEW", "CLOSE_SIMULATED_CASE"]
    assert r["performance"]["final_disposition"] == "FLAGGED_FOR_REVIEW"


def test_longer_delay_only_adds_waits():
    r = run_case(load_scenario("S3_missing_information"), SimulationConfig(environment=EnvironmentConfig(response_delay=3)))
    assert [a.split("(")[0] for a in r["actions"]].count("WAIT_FOR_NEW_INFORMATION") == 3
    assert r["performance"]["final_disposition"] == "ROUTINE_REVIEW_QUEUE"


def random_case(rng, i):
    clinical, hidden = {}, {}
    ranges = {"resp_rate": (8, 40), "systolic_bp": (80, 180), "diastolic_bp": (40, 79), "spo2": (82, 100)}
    for f in CLINICAL_FIELDS:
        v = (float(rng.integers(*ranges[f])) if f in ranges else bool(rng.random() < 0.1))
        u = rng.random()
        if u < 0.6:
            clinical[f] = v
        elif u < 0.85:
            hidden[f] = v
        else:
            hidden[f] = UNAVAILABLE
    p = rng.dirichlet([1, 1, 1])
    quality = "poor" if rng.random() < 0.2 else "adequate"
    return SimulatedCase(case_id=f"R-{i}", title="random", age=int(rng.integers(1, 95)), clinical=clinical, hidden=hidden,
                         p_raw=[float(x) for x in p / p.sum()], view=rng.choice(["AP", "PA", None]),
                         view_on_request=rng.choice(["AP", "PA", None]), image_quality={"status": quality, "issues": []},
                         quality_review_outcome={"repeat_acquired": bool(rng.random() < 0.5),
                                                 "p_raw": [float(x) for x in rng.dirichlet([1, 1, 1])], "note": "r"},
                         response_delay=int(rng.integers(1, 4)))


def test_property_random_cases_always_terminate_safely_without_repeats():
    rng = np.random.default_rng(7)
    for i in range(400):
        r = run_case(random_case(rng, i))
        assert r["final_state"]["status"] == "CLOSED", r["termination_reason"]
        p = r["performance"]
        assert p["safety_respected"], (i, p["safety_violations"], r["actions"])
        non_wait = [a for a in r["actions"] if not a.startswith("WAIT")]
        assert len(non_wait) == len(set(non_wait))                   # no repeated action
        assert all(rec["feedback"]["ok"] for rec in r["records"])    # no action rejected by the environment
        assert r["cycles"] <= 12


def test_performance_measure_uses_ground_truth():
    """A lazy policy that skips the request would route S8 to routine; the external judge must catch the hidden red flag."""
    from src.agent.performance import evaluate_episode
    from src.agent.config import ScoringWeights
    case = load_scenario("S8_new_information")
    sim = Simulation(case)
    from src.agent.actions import Action, ActionType
    init = sim.env.snapshot()
    recs = []
    for a in (Action(ActionType.UPDATE_CASE_STATUS, {"status": "ROUTINE_REVIEW_QUEUE"}), Action(ActionType.CLOSE_SIMULATED_CASE)):
        before = sim.env.snapshot()
        fb = sim.env.execute(a)
        recs.append({"decision": {"action": a.to_dict()}, "feedback": fb, "env_before": before, "env_after": sim.env.snapshot()})
    score = evaluate_episode(case, recs, sim.env.snapshot(), "closed", ScoringWeights(), AgentConfig(), init)
    assert not score["safety_respected"]
    assert any("not prioritised" in v for v in score["safety_violations"])
    good = run_case(load_scenario("S8_new_information"))["performance"]
    assert good["total"] > score["total"]
