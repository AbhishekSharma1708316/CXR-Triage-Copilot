"""Imaging assessment for the agent: the DenseNet121 output treated as EVIDENCE, never as clinical urgency.

What this module returns for one X-ray (real or simulated):
  * the three calibrated class probabilities (prior correction + temperature, fitted on validation data in notebook 03b),
  * the predominant imaging pattern (the most probable calibrated class) - a description, not a triage level,
  * the AP / PA / unknown view (never guessed),
  * a "rule-out check": may imaging ALONE support the non-prioritised (routine) review path?
  * a simple image-quality screen,
  * where the numbers came from: "model" (real DenseNet121 inference) or "synthetic" (a scenario value).

Design decision (see docs/AGENT_DESIGN.md, "Imaging is evidence"):
  The old policy said "Urgent if P(opacity) >= 0.39 (AP) / 0.12 (PA)". That is gone from the agent: an imaging
  probability can NEVER make a case urgent. Clinical urgency comes only from sourced clinical rules.
  The only imaging probability cut-off the agent still uses is the validated rule-out operating point
  (P(normal) >= t_routine, chosen on the validation set to keep opacity cases out of Routine and measured once on the
  held-out test set: 0.9% opacity sent to Routine overall). It can only BLOCK the routine path (send the case to a human);
  it can never raise urgency. It can be switched off (rule_out_mode="argmax_only") to compare behaviour.
"""
from __future__ import annotations

import numpy as np

from src.imaging.policy import THRESHOLDS, THRESHOLDS_VIEW_UNKNOWN, calibrate

CLASS_NAMES = ("Normal", "No Lung Opacity / Not Normal", "Lung Opacity")
SOURCES = {"model": "DenseNet121 inference on the uploaded image",
           "synthetic": "SIMULATED model output (scenario value, not produced by DenseNet121)"}
RULE_OUT_MODES = ("validated_operating_point", "argmax_only")

# Heuristic image-quality screen. These are NOT validated radiographic quality criteria: they only catch images that are
# obviously unusable (almost blank, almost uniform, or mostly saturated). Documented as a demonstration heuristic.
QUALITY_LIMITS = {"min_std": 20.0, "max_saturated_fraction": 0.5, "min_mean": 25.0, "max_mean": 230.0}


def normalise_view(view) -> str | None:
    v = view.strip().upper() if isinstance(view, str) else None
    return v if v in ("AP", "PA") else None


def rule_out_operating_point(view: str | None) -> float:
    """t_routine for the view, from the frozen validation-set policy (strictest one when the view is unknown)."""
    return THRESHOLDS[view][1] if view in THRESHOLDS else THRESHOLDS_VIEW_UNKNOWN[1]


def assess_quality(img_u8: np.ndarray) -> dict:
    """Simple screen on the grayscale image. status is 'adequate' or 'poor'; every issue is listed."""
    a = np.asarray(img_u8, dtype=np.float32)
    std, mean = float(a.std()), float(a.mean())
    saturated = float(((a <= 5) | (a >= 250)).mean())
    issues = []
    if std < QUALITY_LIMITS["min_std"]:
        issues.append(f"very low contrast (pixel standard deviation {std:.1f})")
    if saturated > QUALITY_LIMITS["max_saturated_fraction"]:
        issues.append(f"{saturated:.0%} of pixels are fully black or white (possible over/under-exposure)")
    if mean < QUALITY_LIMITS["min_mean"]:
        issues.append(f"image is very dark (mean intensity {mean:.0f})")
    elif mean > QUALITY_LIMITS["max_mean"]:
        issues.append(f"image is very bright (mean intensity {mean:.0f})")
    return {"status": "poor" if issues else "adequate", "issues": issues, "method": "heuristic screen (not validated)",
            "metrics": {"std": round(std, 1), "mean": round(mean, 1), "saturated_fraction": round(saturated, 3)}}


def assess_imaging(p_raw, view=None, source: str = "synthetic", quality: dict | None = None,
                   rule_out_mode: str = "validated_operating_point", warnings=()) -> dict:
    """Turn three raw softmax probabilities into the imaging evidence the agent perceives."""
    if source not in SOURCES:
        raise ValueError(f"source must be one of {sorted(SOURCES)}")
    if rule_out_mode not in RULE_OUT_MODES:
        raise ValueError(f"rule_out_mode must be one of {RULE_OUT_MODES}")
    p = calibrate(p_raw)
    view = normalise_view(view)
    idx = int(np.argmax(p))
    t = rule_out_operating_point(view)
    if rule_out_mode == "validated_operating_point":
        supported = bool(p[0] >= t)
        basis = (f"calibrated P(normal) {p[0]:.0%} {'>=' if supported else '<'} validated rule-out operating point {t:.0%} "
                 f"({'view ' + view if view else 'view unknown: strictest operating point'})")
    else:
        supported = idx == 0
        basis = "predominant pattern is Normal (argmax-only mode, no validated operating point)"
    quality = quality or {"status": "adequate", "issues": [], "method": "not assessed (assumed adequate by scenario)"}
    return {
        "source": source, "source_label": SOURCES[source],
        "p_raw": [round(float(x), 4) for x in p_raw],
        "p_normal": round(float(p[0]), 4), "p_not_normal": round(float(p[1]), 4), "p_opacity": round(float(p[2]), 4),
        "predicted_class": CLASS_NAMES[idx], "predicted_class_index": idx,
        "view": view, "view_known": view is not None,
        "rule_out": {"supported": supported, "operating_point": t, "mode": rule_out_mode, "basis": basis},
        "quality": quality, "warnings": list(warnings),
    }
