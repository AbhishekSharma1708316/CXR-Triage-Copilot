"""The agent's action vocabulary (its actuators) and the workflow statuses of a simulated case."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class ActionType(str, Enum):
    REQUEST_MISSING_INFORMATION = "REQUEST_MISSING_INFORMATION"
    REQUEST_IMAGE_QUALITY_REVIEW = "REQUEST_IMAGE_QUALITY_REVIEW"
    WAIT_FOR_NEW_INFORMATION = "WAIT_FOR_NEW_INFORMATION"
    PRIORITIZE_CASE_FOR_REVIEW = "PRIORITIZE_CASE_FOR_REVIEW"
    FLAG_FOR_HUMAN_REVIEW = "FLAG_FOR_HUMAN_REVIEW"
    UPDATE_CASE_STATUS = "UPDATE_CASE_STATUS"
    CLOSE_SIMULATED_CASE = "CLOSE_SIMULATED_CASE"


class CaseStatus(str, Enum):
    NEW = "NEW"                                                   # just arrived, nothing decided
    IN_ASSESSMENT = "IN_ASSESSMENT"                               # a requested answer arrived; agent re-assessing
    AWAITING_INFORMATION = "AWAITING_INFORMATION"                 # agent asked for missing clinical data / view
    AWAITING_IMAGE_QUALITY_REVIEW = "AWAITING_IMAGE_QUALITY_REVIEW"
    FLAGGED_FOR_REVIEW = "FLAGGED_FOR_REVIEW"                     # human review requested, standard priority
    PRIORITIZED_FOR_REVIEW = "PRIORITIZED_FOR_REVIEW"             # human review requested, top of the queue
    ROUTINE_REVIEW_QUEUE = "ROUTINE_REVIEW_QUEUE"                 # complete, consistent, no concern: routine reporting
    CLOSED = "CLOSED"                                             # handed off; terminal


# Statuses that mean "a disposition has been made" (the case may then be closed)
DISPOSITIONS = (CaseStatus.FLAGGED_FOR_REVIEW, CaseStatus.PRIORITIZED_FOR_REVIEW, CaseStatus.ROUTINE_REVIEW_QUEUE)

# Disposition -> the existing three-level priority label, so the RAG cards / explainer / verifier can be reused.
DISPOSITION_LEVEL = {CaseStatus.ROUTINE_REVIEW_QUEUE: "Routine", CaseStatus.FLAGGED_FOR_REVIEW: "Review soon",
                     CaseStatus.PRIORITIZED_FOR_REVIEW: "Urgent"}

ACTION_DESCRIPTIONS = {
    ActionType.REQUEST_MISSING_INFORMATION: "Ask the (simulated) ward / radiographer for missing clinical data or the X-ray view.",
    ActionType.REQUEST_IMAGE_QUALITY_REVIEW: "Ask the (simulated) radiographer to review image quality / consider a repeat film.",
    ActionType.WAIT_FOR_NEW_INFORMATION: "Let simulated time pass until an outstanding request is answered.",
    ActionType.PRIORITIZE_CASE_FOR_REVIEW: "Move the case to the top of the clinician review queue (clinical red flag).",
    ActionType.FLAG_FOR_HUMAN_REVIEW: "Request clinician review at standard priority, with the reasons attached.",
    ActionType.UPDATE_CASE_STATUS: "Route a complete, consistent, concern-free case to the routine reporting queue.",
    ActionType.CLOSE_SIMULATED_CASE: "Hand the case off and end the episode (only after a disposition).",
}


@dataclass(frozen=True)
class Action:
    type: ActionType
    params: dict = field(default_factory=dict, hash=False, compare=True)

    def to_dict(self) -> dict:
        return {"type": self.type.value, "params": dict(self.params)}

    def signature(self) -> tuple:
        """Used to detect repeated identical actions."""
        return (self.type.value, tuple(sorted((k, str(v)) for k, v in self.params.items())))

    def __str__(self) -> str:
        if not self.params:
            return self.type.value
        args = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.type.value}({args})"
