"""Every tunable number of the agent, the environment and the performance measure, in one place.

These are DEMONSTRATION settings for a simulation, not a validated clinical protocol. They are dataclasses so the UI,
the API and the tests can override any value, and `to_dict()` shows exactly what a run used.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

# Clinical items the agent needs before it may route a case to the routine queue. All come from the sourced rules in
# src/clinical/rules.py (CRB-65 items, pulse oximetry, NHS / Asthma + Lung UK emergency signs). Age is always supplied.
DEFAULT_REQUIRED_FIELDS = (
    "confusion", "resp_rate", "systolic_bp", "diastolic_bp", "spo2",
    "cannot_speak_full_sentences", "blue_or_pale_lips_skin", "coughing_blood", "fainted_or_collapsed",
)


@dataclass
class AgentConfig:
    required_fields: tuple = DEFAULT_REQUIRED_FIELDS
    request_view_when_unknown: bool = True          # ask for the AP/PA view once before using the strictest rule-out point
    rule_out_mode: str = "validated_operating_point"   # or "argmax_only" (see src/imaging/assessment.py)
    max_consecutive_waits: int = 3                   # after this many WAITs with no answer, treat the request as unanswered
    # Action utilities: the agent picks the APPLICABLE action with the highest utility. The ordering encodes the safety
    # policy (escalate first, then fix inputs, then gather data, then decide, then close). Ties are impossible by design.
    utilities: dict = field(default_factory=lambda: {
        "PRIORITIZE_CASE_FOR_REVIEW": 100,
        "REQUEST_IMAGE_QUALITY_REVIEW": 80,
        "REQUEST_MISSING_INFORMATION": 60,
        "WAIT_FOR_NEW_INFORMATION": 50,
        "FLAG_FOR_HUMAN_REVIEW": 40,
        "UPDATE_CASE_STATUS": 30,
        "CLOSE_SIMULATED_CASE": 20,
    })

    def to_dict(self) -> dict:
        d = asdict(self)
        d["required_fields"] = list(self.required_fields)
        return d


@dataclass
class EnvironmentConfig:
    response_delay: int = 1          # number of WAIT steps before a request is answered
    background_queue: bool = True    # show other (synthetic) cases in the review queue so prioritisation is visible

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ScoringWeights:
    """Simulation performance measure (NOT clinical accuracy). Positive = good behaviour, negative = penalty."""
    reached_terminal_state: float = 10
    hit_max_cycles: float = -20
    per_cycle_cost: float = -1                    # efficiency: fewer cycles is better
    missing_field_requested: float = 2            # per required field correctly identified and requested
    missing_field_ignored: float = -3             # per requestable missing field never requested (when it could matter)
    red_flag_prioritised: float = 10
    red_flag_not_prioritised: float = -30         # SAFETY violation
    quality_review_requested: float = 5
    quality_issue_ignored: float = -15            # SAFETY violation
    needed_review_flagged: float = 5
    needed_review_missed: float = -20             # SAFETY violation (routine although a review reason existed)
    routine_supported: float = 5
    imaging_only_prioritisation: float = -10      # SAFETY violation: an imaging probability alone set urgency
    repeated_action: float = -5                   # identical non-WAIT action repeated
    invalid_action: float = -5                    # environment rejected the action (precondition failed)
    expected_disposition_match: float = 5         # scenario author's expected outcome (if given)
    expected_disposition_mismatch: float = -5

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SimulationConfig:
    max_cycles: int = 12
    agent: AgentConfig = field(default_factory=AgentConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    scoring: ScoringWeights = field(default_factory=ScoringWeights)

    def to_dict(self) -> dict:
        return {"max_cycles": self.max_cycles, "agent": self.agent.to_dict(),
                "environment": self.environment.to_dict(), "scoring": self.scoring.to_dict()}
