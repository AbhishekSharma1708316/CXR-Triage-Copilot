"""The simulated clinical case-management environment (the "E" in PEAS).

It owns the TRUE state of the world: the patient record, the hidden answers that only arrive when requested,
the imaging output, the review queue and simulated time. The agent never touches this state directly: it receives a
percept from `percept()` and changes the world only through `execute(action)` (its actuators).

Every action:
  1. is checked against the environment's own preconditions (an invalid action is rejected and reported),
  2. changes the state (status, queue, pending requests ...),
  3. advances simulated time by one step, after which due responses are delivered (new information appears).
"""
from __future__ import annotations

import copy

from src.agent.actions import DISPOSITIONS, Action, ActionType, CaseStatus
from src.agent.case import CLINICAL_FIELDS, UNAVAILABLE, SimulatedCase
from src.agent.config import EnvironmentConfig

PRIORITY_RANK = {"high": 0, "standard": 1, "routine": 2}
BACKGROUND_QUEUE = [            # other SIMULATED cases already waiting, so queue changes are visible
    {"case_id": "SIM-BG-101", "priority": "high", "note": "simulated background case"},
    {"case_id": "SIM-BG-102", "priority": "standard", "note": "simulated background case"},
    {"case_id": "SIM-BG-103", "priority": "standard", "note": "simulated background case"},
    {"case_id": "SIM-BG-104", "priority": "routine", "note": "simulated background case"},
]


class ClinicalCaseEnvironment:
    def __init__(self, case: SimulatedCase, config: EnvironmentConfig | None = None, imaging: dict | None = None):
        """`imaging` = real model output {"p_raw", "view", "quality", "warnings", ...}; otherwise the case's synthetic p_raw."""
        if imaging is None and case.p_raw is None:
            raise ValueError("the case has no simulated p_raw and no real imaging output was supplied")
        self.case = case
        self.config = config or EnvironmentConfig()
        self._real_imaging = copy.deepcopy(imaging)
        self.reset()

    # ----------------------------------------------------------------------------------------------------------
    def reset(self):
        c = self.case
        self.time = 0
        self.status = CaseStatus.NEW
        self.record = c.initial_clinical()
        if self._real_imaging is not None:
            img = copy.deepcopy(self._real_imaging)
            img["source"] = "model"
        else:
            img = {"p_raw": list(c.p_raw), "view": c.view, "quality": copy.deepcopy(c.image_quality),
                   "warnings": [], "source": "synthetic"}
        self.imaging = img
        self.pending: list[dict] = []
        self.unavailable: list[str] = []
        self.quality_review = {"requested": False, "completed": False, "outcome": None}
        self.human_review_requested = False
        self.priority = None
        self.review_reasons: list[str] = []
        self.queue = [dict(q) for q in BACKGROUND_QUEUE] if self.config.background_queue else []
        self._arrival = len(self.queue)
        self.events: list[dict] = [{"time": 0, "event": f"Case {c.case_id} arrived (SIMULATED case)."}]
        self.last_feedback = None
        self._new_info: list[str] = []
        self.closed_note = None

    @property
    def delay(self) -> int:
        return max(1, self.case.response_delay if self.case.response_delay is not None else self.config.response_delay)

    def is_terminal(self) -> bool:
        return self.status == CaseStatus.CLOSED

    def queue_position(self):
        for i, q in enumerate(self.queue):
            if q["case_id"] == self.case.case_id:
                return i + 1
        return None

    # ----------------------------------------------------------------------------------------------------------
    # Sensors: what the agent is allowed to see
    # ----------------------------------------------------------------------------------------------------------
    def percept(self) -> dict:
        p = {
            "time": self.time,
            "case_id": self.case.case_id,
            "synthetic_case": self.case.synthetic,
            "status": self.status.value,
            "patient": {"age": self.case.age, "symptoms": list(self.case.symptoms)},
            "clinical": dict(self.record),                                   # None = not provided (NOT normal)
            "imaging": copy.deepcopy({k: v for k, v in self.imaging.items() if k in
                                      ("p_raw", "view", "quality", "warnings", "source")}),
            "unavailable_fields": list(self.unavailable),
            "pending_requests": copy.deepcopy(self.pending),
            "quality_review": copy.deepcopy(self.quality_review),
            "human_review_requested": self.human_review_requested,
            "queue_position": self.queue_position(),
            "queue_length": len(self.queue),
            "last_action_feedback": copy.deepcopy(self.last_feedback),
            "new_information": list(self._new_info),
        }
        return p

    def snapshot(self) -> dict:
        """Full environment state for the 'before / after' view (includes things the agent does not sense, e.g. hidden)."""
        return {
            "time": self.time, "status": self.status.value, "clinical": dict(self.record),
            "missing": [k for k in CLINICAL_FIELDS if self.record.get(k) is None],
            "view": self.imaging.get("view"), "image_quality": self.imaging.get("quality", {}).get("status"),
            "imaging_source": self.imaging.get("source"), "p_raw": list(self.imaging.get("p_raw", [])),
            "pending_requests": [", ".join(r["fields"]) if r["kind"] == "information" else "image quality review"
                                 for r in self.pending],
            "unavailable": list(self.unavailable), "human_review_requested": self.human_review_requested,
            "priority": self.priority, "queue_position": self.queue_position(), "queue_length": len(self.queue),
            "queue": [f"{q['case_id']} ({q['priority']})" for q in self.queue],
        }

    # ----------------------------------------------------------------------------------------------------------
    # Actuators: how the agent changes the world
    # ----------------------------------------------------------------------------------------------------------
    def execute(self, action: Action) -> dict:
        before = self.status
        self._new_info = []
        ok, msg = self._apply(action)
        self.time += 1
        delivered = self._deliver_due()
        fb = {"action": str(action), "ok": ok, "message": msg, "responses": delivered,
              "status_before": before.value, "status_after": self.status.value, "time": self.time}
        self.last_feedback = fb
        self.events.append({"time": self.time, "event": f"{action}: {msg}"})
        for d in delivered:
            self.events.append({"time": self.time, "event": d})
        return fb

    def _apply(self, a: Action) -> tuple[bool, str]:
        if self.status == CaseStatus.CLOSED:
            return False, "Rejected: the case is already closed."
        t = a.type
        if t == ActionType.REQUEST_MISSING_INFORMATION:
            wanted = list(a.params.get("fields", []))
            pending = {f for r in self.pending for f in r.get("fields", [])}
            bad = [f for f in wanted if not self._is_missing(f) or f in pending]
            if not wanted or bad:
                return False, f"Rejected: nothing requestable in {wanted or '[]'} (already known, pending or unknown field: {bad})."
            self.pending.append({"kind": "information", "fields": wanted, "requested_at": self.time,
                                 "due": self.time + 1 + self.delay})
            self.status = CaseStatus.AWAITING_INFORMATION if self.status not in DISPOSITIONS else self.status
            return True, f"Request sent for: {', '.join(wanted)}. Answer expected in {self.delay} step(s)."
        if t == ActionType.REQUEST_IMAGE_QUALITY_REVIEW:
            if self.imaging.get("quality", {}).get("status") != "poor" or self.quality_review["requested"]:
                return False, "Rejected: no unresolved image-quality problem to review."
            self.quality_review["requested"] = True
            self.pending.append({"kind": "quality_review", "fields": [], "requested_at": self.time, "due": self.time + 1 + self.delay})
            self.status = CaseStatus.AWAITING_IMAGE_QUALITY_REVIEW if self.status not in DISPOSITIONS else self.status
            return True, f"Image-quality review requested from the (simulated) radiographer. Answer expected in {self.delay} step(s)."
        if t == ActionType.WAIT_FOR_NEW_INFORMATION:
            if not self.pending:
                return False, "Rejected: there is no outstanding request to wait for."
            return True, "Waited one time step for outstanding responses."
        if t == ActionType.PRIORITIZE_CASE_FOR_REVIEW:
            if self.priority == "high":
                return False, "Rejected: the case is already prioritised."
            self._enqueue("high")
            self.human_review_requested = True
            self.review_reasons = list(a.params.get("reasons", []))
            self.status = CaseStatus.PRIORITIZED_FOR_REVIEW
            return True, f"Case moved to position {self.queue_position()} of {len(self.queue)} in the clinician review queue (high priority)."
        if t == ActionType.FLAG_FOR_HUMAN_REVIEW:
            if self.human_review_requested:
                return False, "Rejected: human review was already requested."
            self._enqueue("standard")
            self.human_review_requested = True
            self.review_reasons = list(a.params.get("reasons", []))
            self.status = CaseStatus.FLAGGED_FOR_REVIEW
            return True, f"Clinician review requested (standard priority): queue position {self.queue_position()} of {len(self.queue)}."
        if t == ActionType.UPDATE_CASE_STATUS:
            target = a.params.get("status")
            if target != CaseStatus.ROUTINE_REVIEW_QUEUE.value:
                return False, f"Rejected: unsupported status {target!r}."
            if self.human_review_requested or self.pending:
                return False, "Rejected: case has a review request or outstanding requests."
            self._enqueue("routine")
            self.status = CaseStatus.ROUTINE_REVIEW_QUEUE
            return True, f"Case routed to the routine reporting queue (position {self.queue_position()} of {len(self.queue)})."
        if t == ActionType.CLOSE_SIMULATED_CASE:
            if self.status not in DISPOSITIONS:
                return False, "Rejected: a case can only be closed after a disposition (flag, prioritise or routine)."
            cancelled = [r for r in self.pending]
            self.pending = []
            self.closed_note = f"{len(cancelled)} outstanding request(s) cancelled at close." if cancelled else None
            self.status = CaseStatus.CLOSED
            return True, "Case handed off and closed in the simulation." + (f" {self.closed_note}" if self.closed_note else "")
        return False, f"Rejected: unknown action {t}."

    def _is_missing(self, f: str) -> bool:
        if f == "view":
            return self.imaging.get("view") is None and "view" not in self.unavailable
        return f in CLINICAL_FIELDS and self.record.get(f) is None and f not in self.unavailable

    def _enqueue(self, priority: str):
        self.queue = [q for q in self.queue if q["case_id"] != self.case.case_id]
        self._arrival += 1
        self.priority = priority
        entry = {"case_id": self.case.case_id, "priority": priority, "note": "this simulated case", "_order": self._arrival}
        for i, q in enumerate(self.queue):
            q.setdefault("_order", i)
        self.queue.append(entry)
        self.queue.sort(key=lambda q: (PRIORITY_RANK[q["priority"]], q["_order"]))

    # ----------------------------------------------------------------------------------------------------------
    # Environment dynamics: responses arrive when they are due
    # ----------------------------------------------------------------------------------------------------------
    def _deliver_due(self) -> list[str]:
        out, keep = [], []
        for r in self.pending:
            if r["due"] > self.time:
                keep.append(r)
                continue
            if r["kind"] == "information":
                out.extend(self._answer_information(r["fields"]))
            else:
                out.append(self._answer_quality_review())
        self.pending = keep
        if out and not self.pending and self.status in (CaseStatus.AWAITING_INFORMATION, CaseStatus.AWAITING_IMAGE_QUALITY_REVIEW):
            self.status = CaseStatus.IN_ASSESSMENT
        return out

    def _answer_information(self, wanted: list[str]) -> list[str]:
        msgs = []
        for f in wanted:
            if f == "view":
                v = self.case.view_on_request
                if v in ("AP", "PA"):
                    self.imaging["view"] = v
                    self._new_info.append("view")
                    msgs.append(f"Radiographer: the X-ray view was {v}.")
                else:
                    self.unavailable.append("view")
                    msgs.append("Radiographer: the X-ray view was not recorded and cannot be confirmed.")
                continue
            v = self.case.hidden.get(f, UNAVAILABLE)
            if v in (None, UNAVAILABLE):
                self.unavailable.append(f)
                msgs.append(f"Ward: {f} could not be obtained.")
            else:
                self.record[f] = v
                self._new_info.append(f)
                msgs.append(f"Ward: {f} = {v}.")
        return msgs

    def _answer_quality_review(self) -> str:
        o = self.case.quality_review_outcome or {}
        self.quality_review["completed"] = True
        if o.get("repeat_acquired") and self.imaging.get("source") == "synthetic" and o.get("p_raw") is not None:
            self.imaging = {"p_raw": list(o["p_raw"]), "view": o.get("view", self.imaging.get("view")),
                            "quality": {"status": "adequate", "issues": [], "method": "radiographer review (simulated)"},
                            "warnings": [], "source": "synthetic"}
            self._new_info.append("imaging")
            self.quality_review["outcome"] = "repeat_acquired"
            return "Radiographer: " + o.get("note", "repeat image acquired; quality adequate.") + " New (SIMULATED) model output received."
        self.quality_review["outcome"] = "quality_confirmed_poor"
        return "Radiographer: " + o.get("note", "quality concern confirmed; no repeat image available.")
