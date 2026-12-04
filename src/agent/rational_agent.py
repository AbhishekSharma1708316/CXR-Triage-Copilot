"""The ONE central agent: a model-based, goal-based rational agent with transparent utility-ordered action selection.

    PERCEIVE  -> perceive(percept): sensor data is interpreted and merged into the internal state (the agent's model
                 of the case). Imaging evidence and clinical rules are evaluated SEPARATELY here.
    THINK     -> decide(): for every action in the repertoire, check its precondition against the internal state; among
                 the applicable ones choose the highest utility (the utilities encode the safety policy).
    ACT       -> the chosen Action is executed by the environment (see simulation.py); the result arrives in the next
                 percept as `last_action_feedback`, and the loop repeats.

No machine learning and no language model decides here: the same state always gives the same action.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field

from src.agent.actions import ACTION_DESCRIPTIONS, DISPOSITIONS, Action, ActionType, CaseStatus
from src.agent.config import AgentConfig
from src.clinical.rules import Intake, clinical_assessment
from src.imaging.assessment import assess_imaging


@dataclass
class AgentState:
    """Everything the agent believes about the current case. Built ONLY from percepts and its own history."""
    case_id: str = ""
    cycle: int = 0
    time: int = 0
    status: str = CaseStatus.NEW.value
    synthetic_case: bool = True
    patient: dict = field(default_factory=dict)
    clinical_inputs: dict = field(default_factory=dict)         # None = unknown, never "normal"
    imaging: dict = field(default_factory=dict)                 # interpreted imaging evidence (assess_imaging)
    clinical: dict = field(default_factory=dict)                # sourced rules: CRB-65 + red flags
    missing_fields: list = field(default_factory=list)          # required, unknown, and still obtainable
    requested_fields: list = field(default_factory=list)
    unavailable_fields: list = field(default_factory=list)      # environment said: cannot be obtained
    unanswered_fields: list = field(default_factory=list)       # agent gave up waiting for these
    abandoned_requests: list = field(default_factory=list)      # [kind, requested_at] of requests it stopped waiting for
    pending_requests: list = field(default_factory=list)
    quality_status: str = "adequate"
    quality_review_requested: bool = False
    quality_review_outcome: str | None = None
    clinical_urgent_reasons: list = field(default_factory=list)
    review_reasons: list = field(default_factory=list)
    conflicts: list = field(default_factory=list)
    reliability_flags: list = field(default_factory=list)
    human_review_requested: bool = False
    awaiting: bool = False
    consecutive_waits: int = 0
    queue_position: int | None = None
    last_feedback: dict | None = None
    new_information: list = field(default_factory=list)
    action_history: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return copy.deepcopy(asdict(self))


@dataclass
class Decision:
    action: Action | None
    goal: str
    rationale: str
    considered: list                 # [{action, applicable, utility, reason}]
    used_information: list
    missing_information: list
    expected_next: str

    def to_dict(self) -> dict:
        return {"action": self.action.to_dict() if self.action else None, "action_text": str(self.action) if self.action else None,
                "goal": self.goal, "rationale": self.rationale, "considered": self.considered,
                "used_information": self.used_information, "missing_information": self.missing_information,
                "expected_next": self.expected_next}


class RationalCXRAgent:
    name = "CXR-Triage Case Agent"
    architecture = "model-based, goal-based agent with utility-ordered action selection (deterministic)"

    def __init__(self, config: AgentConfig | None = None):
        self.config = config or AgentConfig()
        self.reset()

    def reset(self):
        self.state = AgentState()

    # ==========================================================================================================
    # PERCEIVE: update the internal model of the world
    # ==========================================================================================================
    def perceive(self, percept: dict) -> AgentState:
        s, cfg = self.state, self.config
        s.cycle += 1
        s.case_id = percept["case_id"]
        s.time = percept["time"]
        s.status = percept["status"]
        s.synthetic_case = percept["synthetic_case"]
        s.patient = dict(percept["patient"])
        s.clinical_inputs = dict(percept["clinical"])
        s.unavailable_fields = list(percept["unavailable_fields"])
        s.pending_requests = [r for r in percept["pending_requests"]
                              if [r["kind"], r["requested_at"]] not in s.abandoned_requests]
        s.human_review_requested = percept["human_review_requested"]
        s.queue_position = percept["queue_position"]
        s.last_feedback = percept["last_action_feedback"]
        s.new_information = list(percept["new_information"])
        s.quality_review_requested = percept["quality_review"]["requested"]
        s.quality_review_outcome = percept["quality_review"]["outcome"]
        if s.quality_review_outcome is None and any(k == "quality_review" for k, _ in s.abandoned_requests):
            s.quality_review_outcome = "unanswered"
        if s.new_information:
            s.consecutive_waits = 0

        # --- imaging evidence (interpreted, never turned into urgency) ------------------------------------------
        raw = percept["imaging"]
        s.imaging = assess_imaging(raw["p_raw"], raw.get("view"), source=raw["source"], quality=raw.get("quality"),
                                   rule_out_mode=cfg.rule_out_mode, warnings=raw.get("warnings", []))
        s.quality_status = s.imaging["quality"]["status"]

        # --- clinical evidence (sourced rules; unknown stays unknown) ---------------------------------------------
        known = {k: v for k, v in s.clinical_inputs.items() if v is not None}
        intake = Intake(age=s.patient["age"], **known)
        s.clinical = clinical_assessment(intake)
        crb = s.clinical["crb65"]["score"]
        s.clinical_urgent_reasons = [f"Red flag: {f['text']} ({f['source']})" for f in s.clinical["red_flags"]]
        if crb >= 3:
            s.clinical_urgent_reasons.append(f"CRB-65 score {crb} (high-risk band, NICE QS110 / BTS)")

        # --- missing information ----------------------------------------------------------------------------------
        gone = set(s.unavailable_fields) | set(s.unanswered_fields)
        pending_fields = {f for r in s.pending_requests for f in r.get("fields", [])}
        missing = [f for f in cfg.required_fields if s.clinical_inputs.get(f) is None and f not in gone]
        if cfg.request_view_when_unknown and not s.imaging["view_known"] and "view" not in gone:
            missing.append("view")
        s.missing_fields = [f for f in missing if f not in pending_fields]
        s.awaiting = bool(s.pending_requests)

        # --- conflicts, reliability and reasons for human review ----------------------------------------------------
        s.conflicts = []
        if s.imaging["rule_out"]["supported"] and (s.clinical_urgent_reasons or crb >= 1):
            s.conflicts.append("Imaging evidence looks reassuring (rule-out supported) but the clinical rules indicate risk: "
                               "the two sources disagree, so no conclusion is drawn without a clinician.")
        s.reliability_flags = []
        if s.patient["age"] < 18:
            s.reliability_flags.append("Patient is a child; the imaging model was trained mostly on adult X-rays.")
        if not s.imaging["view_known"]:
            s.reliability_flags.append("X-ray view unknown: the strictest (view-unknown) rule-out operating point is used; "
                                       "no AP/PA value is assumed.")
        s.reliability_flags += [f"Input warning: {w}" for w in s.imaging["warnings"]]

        r = []
        if not s.imaging["rule_out"]["supported"]:
            r.append(f"Imaging does not support rule-out (predominant pattern: {s.imaging['predicted_class']}; "
                     f"{s.imaging['rule_out']['basis']}). A radiologist should read it.")
        r += s.conflicts
        if 1 <= crb <= 2:
            r.append(f"CRB-65 score {crb} (intermediate-risk band; NICE CG191: discuss / consider hospital assessment).")
        not_obtained = [f for f in cfg.required_fields if s.clinical_inputs.get(f) is None and f in gone]
        if not_obtained:
            r.append("Required information could not be obtained: " + ", ".join(not_obtained)
                     + ". Unknown is never treated as normal, so routine cannot be confirmed.")
        if s.quality_status == "poor" and s.quality_review_outcome is not None:
            r.append("Image quality concern " + ("confirmed by the (simulated) radiographer" if s.quality_review_outcome ==
                     "quality_confirmed_poor" else "not resolved (no answer to the quality review)")
                     + "; the imaging evidence is unreliable.")
        if s.patient["age"] < 18:
            r.append("Child: imaging model reliability is lower for children.")
        s.review_reasons = r
        return s

    # ==========================================================================================================
    # THINK / DECIDE
    # ==========================================================================================================
    def _preconditions(self) -> dict:
        """action type -> (applicable, reason, params). Each precondition reads ONLY the internal state."""
        s = self.state
        closed = s.status == CaseStatus.CLOSED.value
        disposed = s.status in {d.value for d in DISPOSITIONS}
        prioritised = s.status == CaseStatus.PRIORITIZED_FOR_REVIEW.value
        waits_left = s.consecutive_waits < self.config.max_consecutive_waits
        quality_pending = s.quality_status == "poor" and s.quality_review_outcome is None
        P = {}

        if closed:
            return {t: (False, "case is closed", {}) for t in ActionType}

        P[ActionType.PRIORITIZE_CASE_FOR_REVIEW] = (
            (True, "clinical urgency from sourced rules: " + "; ".join(s.clinical_urgent_reasons), {"reasons": s.clinical_urgent_reasons})
            if s.clinical_urgent_reasons and not prioritised else
            (False, "already prioritised" if prioritised else
             "no clinical red flag and CRB-65 < 3 (imaging probabilities alone never prioritise a case)", {}))

        P[ActionType.REQUEST_IMAGE_QUALITY_REVIEW] = (
            (True, "image quality screen reports: " + "; ".join(s.imaging["quality"]["issues"] or ["poor quality"]), {})
            if s.quality_status == "poor" and not s.quality_review_requested and not prioritised else
            (False, "quality review already requested" if s.quality_review_requested else
             ("case already prioritised; a quality review cannot change that" if prioritised and s.quality_status == "poor"
              else "image quality adequate"), {}))

        if s.missing_fields and not prioritised:
            P[ActionType.REQUEST_MISSING_INFORMATION] = (
                True, "required information is unknown and still obtainable: " + ", ".join(s.missing_fields),
                {"fields": list(s.missing_fields)})
        else:
            P[ActionType.REQUEST_MISSING_INFORMATION] = (
                False, "case already prioritised: more data cannot change the disposition (no value of information)"
                if s.missing_fields else "no obtainable information is missing", {})

        if s.awaiting and waits_left:
            P[ActionType.WAIT_FOR_NEW_INFORMATION] = (True, f"{len(s.pending_requests)} request(s) outstanding", {})
        elif s.awaiting:
            P[ActionType.WAIT_FOR_NEW_INFORMATION] = (False, f"waited {s.consecutive_waits} times with no answer; giving up", {})
        else:
            P[ActionType.WAIT_FOR_NEW_INFORMATION] = (False, "nothing outstanding to wait for", {})

        blocked = s.awaiting and waits_left
        if s.human_review_requested:
            P[ActionType.FLAG_FOR_HUMAN_REVIEW] = (False, "human review already requested", {})
        elif blocked:
            P[ActionType.FLAG_FOR_HUMAN_REVIEW] = (False, "waiting for requested information first", {})
        elif quality_pending:
            P[ActionType.FLAG_FOR_HUMAN_REVIEW] = (False, "image quality review not done yet", {})
        elif s.review_reasons:
            P[ActionType.FLAG_FOR_HUMAN_REVIEW] = (True, f"{len(s.review_reasons)} reason(s) need a clinician",
                                                   {"reasons": list(s.review_reasons)})
        else:
            P[ActionType.FLAG_FOR_HUMAN_REVIEW] = (False, "no reason for review found", {})

        routine_blockers = []
        if s.human_review_requested or disposed:
            routine_blockers.append("a disposition already exists")
        if s.awaiting:
            routine_blockers.append("requests outstanding")
        if s.missing_fields:
            routine_blockers.append("missing information")
        if s.quality_status != "adequate":
            routine_blockers.append("image quality not adequate")
        if s.review_reasons:
            routine_blockers.append("review reasons exist")
        if s.clinical_urgent_reasons:
            routine_blockers.append("clinical red flags")
        P[ActionType.UPDATE_CASE_STATUS] = (
            (True, "complete information, adequate image, imaging supports rule-out, no clinical risk, no conflict",
             {"status": CaseStatus.ROUTINE_REVIEW_QUEUE.value})
            if not routine_blockers else (False, "routine blocked: " + ", ".join(routine_blockers), {}))

        if disposed and not (s.awaiting and waits_left and not prioritised):
            P[ActionType.CLOSE_SIMULATED_CASE] = (True, f"disposition made ({s.status})", {})
        else:
            P[ActionType.CLOSE_SIMULATED_CASE] = (False, "no disposition yet" if not disposed else "requests outstanding", {})
        return P

    def _goal(self) -> str:
        s = self.state
        if s.status == CaseStatus.CLOSED.value:
            return "Done: case closed"
        if s.clinical_urgent_reasons and s.status != CaseStatus.PRIORITIZED_FOR_REVIEW.value:
            return "Safety first: get a clinician to this case now"
        if s.quality_status == "poor" and s.quality_review_outcome is None:
            return "Make sure the imaging evidence is usable"
        if s.missing_fields or s.awaiting:
            return "Complete the information needed for a safe decision"
        if s.status not in {d.value for d in DISPOSITIONS}:
            return "Reach a safe, supported workflow disposition"
        return "Hand off the case (close the episode)"

    def decide(self) -> Decision:
        s, util = self.state, self.config.utilities
        pre = self._preconditions()
        considered = []
        for t in ActionType:
            ok, why, params = pre[t]
            considered.append({"action": t.value, "applicable": ok, "utility": util[t.value] if ok else None, "reason": why,
                               "params": params})
        applicable = [c for c in considered if c["applicable"]]
        used = self._used_information()
        missing = list(s.missing_fields) + [f"{f} (pending)" for r in s.pending_requests for f in r.get("fields", [])]
        if not applicable:
            return Decision(None, self._goal(), "No action is applicable.", considered, used, missing, "stop")
        best = max(applicable, key=lambda c: c["utility"])          # utilities are distinct -> deterministic
        action = Action(ActionType(best["action"]), best["params"])
        others = [c["action"] for c in applicable if c is not best]
        rationale = (f"{best['action']} chosen because {best['reason']}. "
                     + (f"Also applicable but lower utility: {', '.join(others)}. " if others else "Only applicable action. ")
                     + ACTION_DESCRIPTIONS[action.type])
        return Decision(action, self._goal(), rationale, considered, used, missing, self._expected_next(action))

    def _used_information(self) -> list:
        s = self.state
        img = s.imaging
        out = [f"Imaging ({img['source_label']}): P(normal) {img['p_normal']:.0%}, P(not normal) {img['p_not_normal']:.0%}, "
               f"P(opacity) {img['p_opacity']:.0%}; predominant pattern {img['predicted_class']}; view {img['view'] or 'unknown'}",
               f"Rule-out check: {img['rule_out']['basis']}",
               f"Image quality: {s.quality_status}",
               f"CRB-65 score {s.clinical['crb65']['score']} from known items (unknown: {', '.join(s.clinical['crb65']['unknown']) or 'none'})",
               f"Red flags: {', '.join(f['id'] for f in s.clinical['red_flags']) or 'none reported'}"]
        if s.patient.get("symptoms"):
            out.append("Symptoms (context only, no rule uses them): " + ", ".join(s.patient["symptoms"]))
        return out

    @staticmethod
    def _expected_next(a: Action) -> str:
        return {
            ActionType.REQUEST_MISSING_INFORMATION: "Wait for the answers, then re-assess with the new information.",
            ActionType.REQUEST_IMAGE_QUALITY_REVIEW: "Wait for the radiographer's answer, then re-assess the imaging evidence.",
            ActionType.WAIT_FOR_NEW_INFORMATION: "Perceive again; if the answers arrived, update the state and decide again.",
            ActionType.PRIORITIZE_CASE_FOR_REVIEW: "Close the case once nothing is outstanding (a clinician will see it first).",
            ActionType.FLAG_FOR_HUMAN_REVIEW: "Close the case: the clinician now owns the decision.",
            ActionType.UPDATE_CASE_STATUS: "Close the case from the routine queue.",
            ActionType.CLOSE_SIMULATED_CASE: "Episode ends.",
        }[a.type]

    # ==========================================================================================================
    # After acting: remember what was done (the environment's answer arrives in the next percept)
    # ==========================================================================================================
    def record_action(self, action: Action, feedback: dict):
        s = self.state
        s.action_history.append({"cycle": s.cycle, "action": str(action), "ok": feedback["ok"], "message": feedback["message"]})
        if action.type == ActionType.REQUEST_MISSING_INFORMATION and feedback["ok"]:
            s.requested_fields += [f for f in action.params["fields"] if f not in s.requested_fields]
        if action.type == ActionType.WAIT_FOR_NEW_INFORMATION:
            s.consecutive_waits += 1
            if s.consecutive_waits >= self.config.max_consecutive_waits and not feedback["responses"]:
                stuck = [f for r in s.pending_requests for f in r.get("fields", [])]
                s.unanswered_fields += [f for f in stuck if f not in s.unanswered_fields]
                s.abandoned_requests += [[r["kind"], r["requested_at"]] for r in s.pending_requests]
        else:
            s.consecutive_waits = 0
