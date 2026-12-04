"""PEAS description of the agent, as data (shown in the app, returned by the API, and documented in docs/AGENT_DESIGN.md)."""
from __future__ import annotations

from src.agent.actions import ACTION_DESCRIPTIONS
from src.agent.config import ScoringWeights

PEAS = {
    "agent": "CXR-Triage Case Agent: ONE simulated, model-based, goal-based rational software agent. "
             "DenseNet121, clinical rules, RAG and the LLM explainer are tools/sensors it uses, not separate agents.",
    "performance_measure": {
        "summary": "Simulation score for behaviour (NOT clinical accuracy), computed by an external evaluator from the "
                   "environment's ground truth. Weights are configurable (src/agent/config.py: ScoringWeights).",
        "criteria": [
            "Appropriate handling: final disposition matches the documented demonstration policy",
            "Correct identification and request of missing required information",
            "Human-review escalation whenever a review reason exists; prioritisation for sourced clinical red flags",
            "No unsupported conclusions: never routine while information is unknown, quality is poor or sources disagree",
            "Poor-quality images sent for quality review",
            "Efficiency: fewer decision cycles",
            "No repeated or invalid actions",
            "Safety constraints respected (violations listed separately)",
            "Terminal state reached within the cycle limit",
        ],
        "weights": ScoringWeights().to_dict(),
    },
    "environment": {
        "summary": "A simulated clinical case-management system holding one SIMULATED case at a time.",
        "contents": ["Virtual patient record (age, symptoms, vital signs, emergency-sign answers)",
                     "Hidden answers released only when the agent asks (some may be unavailable)",
                     "Chest X-ray evidence: SIMULATED probabilities, or real DenseNet121 output for an uploaded image",
                     "Image view (AP / PA / unknown) and image-quality condition",
                     "Clinician review queue with simulated background cases",
                     "Case workflow status and simulated time"],
        "properties": {
            "observable": "Partially observable (hidden answers, unknown view, unreliable images)",
            "agents": "Single agent",
            "deterministic": "Deterministic (same case + config -> same episode)",
            "episodic": "Sequential within a case (earlier actions change later percepts); episodic across cases",
            "static": "Dynamic in a simple way: responses arrive after a delay while the agent waits",
            "discrete": "Discrete time steps, actions and statuses",
            "known": "Known: the agent knows what each action does",
        },
    },
    "actuators": {k.value: v for k, v in ACTION_DESCRIPTIONS.items()},
    "sensors": ["X-ray model output: three class probabilities (real or SIMULATED, always labelled)",
                "Image view and image-quality indicators",
                "Patient inputs: age, symptoms, vital signs, emergency-sign answers (missing = unknown, never normal)",
                "Case status, queue position and outstanding requests",
                "Environment feedback on the last action (accepted / rejected, responses received)",
                "List of newly arrived information"],
}
