"""A SIMULATED patient case: what the environment knows at the start, and what it will reveal when asked.

Every case built from this class is synthetic. `synthetic_imaging` is True whenever the probabilities are scenario
values instead of real DenseNet121 output, and the UI / API label it as SIMULATED.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Optional

from src.clinical.rules import Intake

CLINICAL_FIELDS = tuple(f.name for f in fields(Intake) if f.name != "age")
UNAVAILABLE = "UNAVAILABLE"          # a hidden value that the environment cannot provide when asked


@dataclass
class SimulatedCase:
    case_id: str
    title: str
    age: int
    description: str = ""
    symptoms: list = field(default_factory=list)            # free text, recorded for context (no unsourced rule uses it)
    clinical: dict = field(default_factory=dict)            # known at the start; a missing key or None = not provided
    hidden: dict = field(default_factory=dict)              # field -> value revealed on request (or "UNAVAILABLE")
    p_raw: Optional[list] = None                            # SIMULATED softmax output (Normal, Not Normal, Opacity)
    view: Optional[str] = None                              # "AP", "PA" or None (unknown)
    view_on_request: Optional[str] = None                   # what the radiographer answers if asked for the view
    image_quality: dict = field(default_factory=lambda: {"status": "adequate", "issues": []})
    quality_review_outcome: dict = field(default_factory=lambda: {"repeat_acquired": False,
                                                                  "note": "Quality concern confirmed; no repeat image available."})
    response_delay: Optional[int] = None                    # overrides EnvironmentConfig.response_delay
    expected_disposition: Optional[str] = None              # scenario author's expectation, used by the performance measure
    expected_behaviour: str = ""
    synthetic: bool = True

    def __post_init__(self):
        self.validate()

    # -------------------------------------------------------------------------------------------------------------
    def validate(self):
        unknown = (set(self.clinical) | set(self.hidden)) - set(CLINICAL_FIELDS)
        if unknown:
            raise ValueError(f"unknown clinical fields: {sorted(unknown)}")
        Intake(age=self.age, **{k: v for k, v in self.clinical.items() if v is not None})     # range checks
        revealed = {k: v for k, v in self.hidden.items() if v not in (None, UNAVAILABLE)}
        Intake(age=self.age, **{**{k: v for k, v in self.clinical.items() if v is not None}, **revealed})
        if self.p_raw is not None:
            from src.imaging.policy import calibrate
            calibrate(self.p_raw)                                       # 3 non-negative values summing to 1
        for v in (self.view, self.view_on_request):
            if v is not None and v not in ("AP", "PA"):
                raise ValueError("view must be 'AP', 'PA' or None")
        if self.image_quality.get("status") not in ("adequate", "poor"):
            raise ValueError("image_quality.status must be 'adequate' or 'poor'")
        o = self.quality_review_outcome
        if o.get("repeat_acquired") and o.get("p_raw") is not None:
            from src.imaging.policy import calibrate
            calibrate(o["p_raw"])

    def initial_clinical(self) -> dict:
        return {k: self.clinical.get(k) for k in CLINICAL_FIELDS}

    def ground_truth_clinical(self) -> dict:
        """Everything that COULD be known (start + obtainable hidden values). Used only by the performance measure."""
        truth = self.initial_clinical()
        for k, v in self.hidden.items():
            if truth.get(k) is None and v not in (None, UNAVAILABLE):
                truth[k] = v
        return truth

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SimulatedCase":
        known = {f.name for f in fields(cls)}
        extra = set(d) - known
        if extra:
            raise ValueError(f"unknown case keys: {sorted(extra)}")
        return cls(**d)
