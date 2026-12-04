# CXR-Triage Copilot v1.0: simulated rational agent (changed + new files only)

Copy the contents of `updated_files/` over the project root (same relative paths). Nothing was deleted.
Not included on purpose: `.env`, `.git`, venvs, caches, model weights, datasets, notebooks and unchanged results.

## New files (24)
| File | Purpose |
|---|---|
| `src/agent/__init__.py` | package exports |
| `src/agent/actions.py` | 7 action types (actuators), case statuses, `Action` |
| `src/agent/case.py` | `SimulatedCase`: synthetic patient, hidden answers, validation |
| `src/agent/config.py` | `AgentConfig` (utilities, required fields), `EnvironmentConfig`, `ScoringWeights`, `SimulationConfig` |
| `src/agent/environment.py` | simulated case-management environment: percept, execute, response dynamics, review queue |
| `src/agent/rational_agent.py` | THE agent: internal state, perceive, preconditions, utility-ordered decide, decision trace |
| `src/agent/simulation.py` | perceive → decide → act → environment update loop, step/run/reset, timeline |
| `src/agent/performance.py` | external performance measure (simulation score, ground truth, safety violations) |
| `src/agent/scenarios.py` | 9 editable SIMULATED scenarios (the 8 requested + "info unavailable") |
| `src/agent/peas.py` | PEAS as data (UI + API) |
| `src/agent/report.py` | final human-review report: fusion v2 → RAG → explainer → verifier |
| `src/imaging/assessment.py` | imaging as evidence: calibrated probs, predominant pattern, validated rule-out check, quality screen, real/SIMULATED source |
| `scripts/run_agent_simulation.py` | CLI: run all scenarios, `--trace`, `--save` |
| `results/agent_simulation/scenario_results.json` | output of that script (simulation scores, not clinical accuracy) |
| `docs/AGENT_DESIGN.md`, `docs/PROJECT_ARCHITECTURE.md`, `docs/SIMULATION_GUIDE.md`, `docs/INTERVIEW_PREPARATION.md` (35 Q&A) | documentation |
| `tests/test_agent.py`, `test_environment.py`, `test_simulation.py`, `test_imaging_assessment.py`, `test_agent_api.py`, `test_demo.py` | new tests |

## Modified files (12)
| File | Change |
|---|---|
| `app/demo.py` | rebuilt: Overview, PEAS, Agent simulation (scenario/edit/custom, Start/Step/Run/Reset, control panel, before/after, timeline, summary, report), Real X-ray + agent, Scenario benchmark |
| `app/api.py` | new `/v2/agent/peas`, `/v2/agent/scenarios`, `/v2/agent/simulate`, `/v2/agent/simulate-image`; v1 kept as legacy; app no longer crashes when weights exist but torch is missing |
| `src/copilot/pipeline.py` | `analyse_image_for_agent` (real DenseNet121 → environment) and `run_agent`; version 1.0.0 |
| `src/copilot/fusion.py` | added `agent_case_facts` (imaging and clinical evidence kept separate; level = agent disposition). `assess_case` unchanged |
| `src/copilot/explainer.py` | prompt accepts agent imaging evidence (no threshold); template driver text for agent policy |
| `src/copilot/verifier.py` | number check works when no `t_urgent` exists |
| `src/imaging/model.py` | `analyse` also returns the heuristic quality screen (preprocessing and checkpoint loading unchanged) |
| `src/clinical/rules.py` | **bug fix**: CRB-65 low BP is systolic **< 90** (NICE CG191/QS110), not ≤ 90 |
| `tests/test_rules.py` | boundary test updated for that fix |
| `tests/test_model.py` | added integration test with the trained checkpoint feeding the agent |
| `requirements.txt` | streamlit >= 1.50 (new `width=` API) |
| `README.md` | agent section, status, commands, structure, test count |

## What did NOT change
DenseNet121 checkpoint, preprocessing, calibration constants, dataset labels, notebooks, v1 policy thresholds (kept only
for reproducing the reported results), knowledge cards, retriever, all existing result files.
