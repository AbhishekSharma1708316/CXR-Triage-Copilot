"""The agent-environment loop:  PERCEIVE -> THINK/DECIDE -> ACT -> ENVIRONMENT CHANGES -> PERCEIVE AGAIN.

`Simulation.step()` runs exactly one cycle and returns a full record of it, so the UI can step through the loop;
`Simulation.run()` repeats until a terminal state or the maximum number of cycles.
"""
from __future__ import annotations

import copy

from src.agent.case import SimulatedCase
from src.agent.config import SimulationConfig
from src.agent.environment import ClinicalCaseEnvironment
from src.agent.performance import evaluate_episode
from src.agent.rational_agent import RationalCXRAgent


def diff_states(before: dict, after: dict) -> list[str]:
    out = []
    for k in after:
        if k == "queue":
            continue
        if before.get(k) != after.get(k):
            if isinstance(after[k], dict):
                for kk in after[k]:
                    if before[k].get(kk) != after[k].get(kk):
                        out.append(f"{k}.{kk}: {before[k].get(kk)} -> {after[k].get(kk)}")
            else:
                out.append(f"{k}: {before.get(k)} -> {after.get(k)}")
    return out


class Simulation:
    def __init__(self, case: SimulatedCase, config: SimulationConfig | None = None, imaging: dict | None = None):
        self.case = case
        self.config = config or SimulationConfig()
        self.env = ClinicalCaseEnvironment(case, self.config.environment, imaging=imaging)
        self.agent = RationalCXRAgent(self.config.agent)
        self.reset()

    def reset(self):
        self.env.reset()
        self.agent.reset()
        self.records: list[dict] = []
        self.done = False
        self.termination_reason: str | None = None
        self.initial_snapshot = self.env.snapshot()

    @property
    def cycle(self) -> int:
        return len(self.records)

    def step(self) -> dict | None:
        if self.done:
            return None
        # 1. PERCEIVE
        percept = self.env.percept()
        state = self.agent.perceive(percept)
        # 2. THINK / DECIDE
        decision = self.agent.decide()
        before = self.env.snapshot()
        if decision.action is None:
            self.done, self.termination_reason = True, "no applicable action (agent stopped safely)"
            rec = {"cycle": self.cycle + 1, "percept": percept, "state": state.to_dict(), "decision": decision.to_dict(),
                   "feedback": {"ok": False, "message": "no action", "responses": []}, "env_before": before,
                   "env_after": before, "changes": []}
            self.records.append(rec)
            return rec
        # 3. ACT (the environment executes it and changes)
        feedback = self.env.execute(decision.action)
        self.agent.record_action(decision.action, feedback)
        after = self.env.snapshot()
        rec = {"cycle": self.cycle + 1, "percept": percept, "state": copy.deepcopy(self.agent.state.to_dict()),
               "decision": decision.to_dict(), "feedback": feedback, "env_before": before, "env_after": after,
               "changes": diff_states(before, after)}
        self.records.append(rec)
        # 4. TERMINATION
        if self.env.is_terminal():
            self.done, self.termination_reason = True, "case closed after a disposition (terminal state)"
        elif self.cycle >= self.config.max_cycles:
            self.done, self.termination_reason = True, f"maximum of {self.config.max_cycles} cycles reached"
        return rec

    def run(self) -> dict:
        while not self.done:
            self.step()
        return self.result()

    def result(self) -> dict:
        final = self.env.snapshot()
        score = evaluate_episode(self.case, self.records, final, self.termination_reason or "running",
                                 self.config.scoring, self.config.agent, self.initial_snapshot) if self.done else None
        return {
            "case": self.case.to_dict(), "synthetic_case": self.case.synthetic,
            "imaging_source": self.env.imaging.get("source"),
            "config": self.config.to_dict(), "done": self.done, "termination_reason": self.termination_reason,
            "cycles": self.cycle, "initial_state": self.initial_snapshot, "final_state": final,
            "actions": [r["decision"]["action_text"] for r in self.records],
            "timeline": [timeline_row(r) for r in self.records], "records": self.records,
            "final_agent_state": self.agent.state.to_dict(), "environment_events": list(self.env.events),
            "performance": score,
        }


def timeline_row(r: dict) -> dict:
    p = r["percept"]
    missing = [k for k, v in p["clinical"].items() if v is None]
    percept = (f"t={p['time']} status={p['status']}; imaging {p['imaging']['source']} view={p['imaging']['view'] or 'unknown'}, "
               f"quality={p['imaging']['quality']['status']}; missing: {', '.join(missing) or 'none'}"
               + (f"; NEW: {', '.join(p['new_information'])}" if p["new_information"] else ""))
    return {"cycle": r["cycle"], "percept": percept, "goal": r["decision"]["goal"],
            "decision": r["decision"]["rationale"], "action": r["decision"]["action_text"],
            "environment_response": r["feedback"]["message"] + (" " + " ".join(r["feedback"]["responses"])
                                                                if r["feedback"].get("responses") else "")}


def run_case(case: SimulatedCase, config: SimulationConfig | None = None, imaging: dict | None = None) -> dict:
    return Simulation(case, config, imaging).run()
