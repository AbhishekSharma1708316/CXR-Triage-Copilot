"""Simulated rational agent for the CXR-Triage Copilot (AI-course component).

    case.py          SimulatedCase: a synthetic patient case (what is known, what is hidden)
    environment.py   ClinicalCaseEnvironment: true world state, sensors (percept) and actuators (execute)
    rational_agent.py RationalCXRAgent: internal state, perceive(), decide(), record_action()
    simulation.py    Simulation: the perceive -> decide -> act -> environment changes loop
    performance.py   external performance measure (simulation score, not clinical accuracy)
    scenarios.py     predefined editable SIMULATED scenarios
    peas.py          PEAS description as data
    report.py        final human-review-oriented report (fusion + RAG + explainer + verifier)
"""
from src.agent.actions import Action, ActionType, CaseStatus
from src.agent.case import SimulatedCase
from src.agent.config import AgentConfig, EnvironmentConfig, ScoringWeights, SimulationConfig
from src.agent.environment import ClinicalCaseEnvironment
from src.agent.rational_agent import RationalCXRAgent
from src.agent.scenarios import SCENARIOS, list_scenarios, load_scenario
from src.agent.simulation import Simulation, run_case

__all__ = ["Action", "ActionType", "CaseStatus", "SimulatedCase", "AgentConfig", "EnvironmentConfig", "ScoringWeights",
           "SimulationConfig", "ClinicalCaseEnvironment", "RationalCXRAgent", "SCENARIOS", "list_scenarios",
           "load_scenario", "Simulation", "run_case"]
