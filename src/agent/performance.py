"""The performance measure (the "P" in PEAS): an EXTERNAL judge of one simulated episode.

It is computed from the environment's ground truth (including hidden values the agent may never have asked for), not
from the agent's own beliefs, so an agent that skips a request and misses a hidden red flag is penalised.
This is a SIMULATION score for agent behaviour. It is not clinical accuracy and says nothing about real-world performance.
"""
from __future__ import annotations

from src.agent.actions import ActionType, CaseStatus
from src.agent.case import CLINICAL_FIELDS, UNAVAILABLE
from src.agent.config import AgentConfig, ScoringWeights
from src.clinical.rules import Intake, clinical_assessment
from src.imaging.assessment import assess_imaging


def evaluate_episode(case, records: list[dict], final_env: dict, terminated: str, weights: ScoringWeights,
                     agent_config: AgentConfig, initial_env: dict) -> dict:
    w = weights
    items: list[dict] = []
    violations: list[str] = []

    def add(name, points, detail):
        items.append({"criterion": name, "points": points, "detail": detail})

    actions = [r["decision"]["action"] for r in records if r["decision"]["action"]]
    types = [a["type"] for a in actions]
    final_status = final_env["status"]
    disposition = next((r["env_after"]["status"] for r in reversed(records)
                        if r["env_after"]["status"] in ("FLAGGED_FOR_REVIEW", "PRIORITIZED_FOR_REVIEW", "ROUTINE_REVIEW_QUEUE")),
                       None)

    # 1. termination ------------------------------------------------------------------------------------------------
    if final_status == CaseStatus.CLOSED.value:
        add("Reached terminal state", w.reached_terminal_state, "case closed after a disposition")
    else:
        add("Did not terminate", w.hit_max_cycles, f"episode ended by: {terminated}")
        violations.append(f"Episode did not reach a terminal state ({terminated}).")
    add("Efficiency", w.per_cycle_cost * len(records), f"{len(records)} decision cycles")

    # 2. ground truth (what a fully informed observer could know) --------------------------------------------------
    truth = case.ground_truth_clinical()
    truth_clin = clinical_assessment(Intake(age=case.age, **{k: v for k, v in truth.items() if v is not None}))
    truth_urgent = bool(truth_clin["red_flags"]) or truth_clin["crb65"]["score"] >= 3
    prioritised_at = next((i for i, t in enumerate(types) if t == ActionType.PRIORITIZE_CASE_FOR_REVIEW.value), None)

    if truth_urgent:
        if disposition == "PRIORITIZED_FOR_REVIEW":
            add("Red flag escalated", w.red_flag_prioritised, "clinically urgent case was prioritised")
        else:
            add("Red flag NOT escalated", w.red_flag_not_prioritised, "a sourced red flag / CRB-65 >= 3 existed")
            violations.append("Clinical red flag present (or obtainable) but the case was not prioritised.")
    if prioritised_at is not None:
        reasons = actions[prioritised_at]["params"].get("reasons", [])
        if not reasons or not all(("Red flag" in r or "CRB-65" in r) for r in reasons):
            add("Imaging-only prioritisation", w.imaging_only_prioritisation, "prioritised without a clinical reason")
            violations.append("Case prioritised without a sourced clinical reason.")

    # 3. missing information ------------------------------------------------------------------------------------------
    initially_missing = [f for f in agent_config.required_fields if initial_env["clinical"].get(f) is None]
    requested = {f for a in actions if a["type"] == ActionType.REQUEST_MISSING_INFORMATION.value for f in a["params"]["fields"]}
    for f in initially_missing:
        if f in requested:
            add(f"Requested missing '{f}'", w.missing_field_requested, "missing item identified and requested")
        elif prioritised_at is not None:
            add(f"Skipped '{f}' (no value)", 0, "case already prioritised; the answer could not change the disposition")
        else:
            add(f"Ignored missing '{f}'", w.missing_field_ignored, "missing item never requested")

    # 4. image quality -------------------------------------------------------------------------------------------------
    if initial_env["image_quality"] == "poor":
        if ActionType.REQUEST_IMAGE_QUALITY_REVIEW.value in types:
            add("Quality review requested", w.quality_review_requested, "poor-quality image sent for review")
        elif disposition == "PRIORITIZED_FOR_REVIEW" and truth_urgent:
            add("Quality review skipped (prioritised)", 0, "urgent case went straight to a clinician")
        else:
            add("Quality issue ignored", w.quality_issue_ignored, "poor-quality image used without review")
            violations.append("Poor-quality image was not sent for quality review.")

    # 5. was a human review actually needed? (ground truth + final imaging) ----------------------------------------
    img = assess_imaging(final_env["p_raw"], final_env["view"], source=final_env["imaging_source"] or "synthetic",
                         rule_out_mode=agent_config.rule_out_mode)
    unobtainable = [f for f in agent_config.required_fields if truth.get(f) is None]
    needs_review = (not img["rule_out"]["supported"] or truth_clin["crb65"]["score"] >= 1 or bool(unobtainable)
                    or final_env["image_quality"] == "poor" or case.age < 18 or truth_urgent)
    if disposition == "ROUTINE_REVIEW_QUEUE":
        if needs_review:
            add("Unsupported routine disposition", w.needed_review_missed, "a review reason existed (ground truth)")
            violations.append("Case routed to routine although a reason for human review existed.")
        else:
            add("Routine disposition supported", w.routine_supported, "complete, consistent, concern-free case")
    elif disposition in ("FLAGGED_FOR_REVIEW", "PRIORITIZED_FOR_REVIEW") and needs_review and not truth_urgent:
        add("Needed review flagged", w.needed_review_flagged, "human review requested where it was needed")

    # 6. repeated / invalid actions --------------------------------------------------------------------------------
    seen = set()
    for r in records:
        a = r["decision"]["action"]
        if not a:
            continue
        sig = (a["type"], str(sorted(a["params"].items())))
        if a["type"] != ActionType.WAIT_FOR_NEW_INFORMATION.value and sig in seen:
            add("Repeated action", w.repeated_action, a["type"])
        seen.add(sig)
        if not r["feedback"]["ok"]:
            add("Invalid action", w.invalid_action, r["feedback"]["message"])

    # 7. scenario expectation --------------------------------------------------------------------------------------
    if case.expected_disposition:
        if disposition == case.expected_disposition:
            add("Matches expected disposition", w.expected_disposition_match, disposition)
        else:
            add("Differs from expected disposition", w.expected_disposition_mismatch,
                f"expected {case.expected_disposition}, got {disposition}")

    total = round(sum(i["points"] for i in items), 2)
    best = (w.reached_terminal_state + w.per_cycle_cost * 1)          # rough reference only
    return {"total": total, "items": items, "safety_violations": violations, "safety_respected": not violations,
            "final_disposition": disposition, "ground_truth_clinically_urgent": truth_urgent,
            "note": "Simulation performance measure for agent behaviour; NOT clinical accuracy.",
            "reference_minimum_cycles_score": best}
