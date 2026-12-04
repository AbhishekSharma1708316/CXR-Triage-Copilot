"""Final human-review-oriented report for a finished episode.

The agent's DISPOSITION is the decision. This module only reuses the existing explain-only stack on top of it:
    agent final state --agent_case_facts (fusion v2)--> case facts
    case facts --select_cards (rule-required + retrieved RAG cards)--> allowed knowledge cards
    case facts + cards --explain (Groq LLM or template) --> verifier--> clinician summary + patient explanation
The LLM never chooses or changes an action; if its answer fails the verifier, the deterministic template is used.
"""
from __future__ import annotations

from src.copilot.explainer import explain
from src.copilot.fusion import agent_case_facts
from src.rag.context import add_question_cards, select_cards


PLAIN_FIELD = {"confusion": "whether the person is newly confused", "resp_rate": "breathing rate",
               "systolic_bp": "blood pressure (top number)", "diastolic_bp": "blood pressure (bottom number)",
               "spo2": "oxygen level", "cannot_speak_full_sentences": "whether they can speak in full sentences",
               "blue_or_pale_lips_skin": "whether lips or skin look blue or pale", "coughing_blood": "whether they cough up blood",
               "fainted_or_collapsed": "whether they fainted or collapsed", "view": "how the X-ray was taken (AP or PA)"}


def plain_steps(actions: list[dict], records: list[dict]) -> list[str]:
    """What the agent did, in everyday words (deterministic, no LLM). Consecutive waits are merged."""
    out = []
    for a, rec in zip(actions, records):
        t = a["type"]
        if t == "REQUEST_MISSING_INFORMATION":
            out.append("Asked the care team for missing details: " + ", ".join(PLAIN_FIELD.get(f, f) for f in a["params"]["fields"]) + ".")
        elif t == "WAIT_FOR_NEW_INFORMATION":
            got = rec["feedback"].get("responses") or []
            msg = "Waited for the answers" + (" and received them." if got else ".")
            if out and out[-1].startswith("Waited for the answers") and not got:
                continue
            out.append(msg)
        elif t == "REQUEST_IMAGE_QUALITY_REVIEW":
            out.append("Asked for the X-ray picture quality to be checked, because the image looked unclear.")
        elif t == "PRIORITIZE_CASE_FOR_REVIEW":
            out.append("Moved the case to the front of the doctor's list because of a warning sign.")
        elif t == "FLAG_FOR_HUMAN_REVIEW":
            out.append("Asked a doctor to look at the case, and attached the reasons.")
        elif t == "UPDATE_CASE_STATUS":
            out.append("Placed the case on the normal doctor review list, because nothing worrying was found and all details were available.")
        elif t == "CLOSE_SIMULATED_CASE":
            out.append("Handed the case over and closed it.")
    return out


def build_final_report(result: dict, retriever, llm=None, question: str | None = None) -> dict:
    state = result["final_agent_state"]
    disposition = (result["performance"] or {}).get("final_disposition")
    case = agent_case_facts(state, disposition)
    recs = [r for r in result["records"] if r["decision"]["action"]]
    steps = plain_steps([r["decision"]["action"] for r in recs], recs)
    case["agent_steps"] = steps
    cards = add_question_cards(select_cards(case, retriever), question, retriever)
    exp = explain(case, cards, llm=llm, question=question)
    return {
        "disposition": disposition, "priority_label": case["final"]["label"],
        "human_review_requested": state["human_review_requested"],
        "case_facts": case, "cards": cards,
        "explanation": exp["answer"], "explanation_source": exp["source"],
        "explanation_attempts": exp["attempts"], "fallback_reason": exp["fallback_reason"],
        "actions_taken": result["actions"], "plain_steps": steps, "termination_reason": result["termination_reason"],
        "simulated": result["synthetic_case"], "imaging_source": result["imaging_source"],
        "disclaimer": "SIMULATED workflow for an AI course demonstration. Not a medical device; not a diagnosis.",
    }
