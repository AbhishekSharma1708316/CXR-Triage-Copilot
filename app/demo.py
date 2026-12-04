"""Streamlit demo: CXR-Triage Copilot with a SIMULATED rational intelligent agent.

Run from the project root:   streamlit run app/demo.py

Tabs
  1. Overview           what the project does, what an agent is, how the pieces fit
  2. PEAS               performance measure, environment, actuators, sensors
  3. Agent simulation   pick / edit / create a SIMULATED case, then Start, Step, Run, Reset and watch the loop
  4. Real X-ray         upload an image: real DenseNet121 output + Grad-CAM feed the same agent
  5. Scenario benchmark run every predefined scenario and compare the performance scores

The agent's action is always chosen by deterministic code (src/agent/rational_agent.py). The language model only writes
the explanation of the finished case, and only text that passes the verifier is shown.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # so `src` imports work with `streamlit run`

from app.api import DISCLAIMER, build_copilot                    # noqa: E402
from src.agent.actions import ACTION_DESCRIPTIONS, ActionType    # noqa: E402
from src.agent.case import CLINICAL_FIELDS, UNAVAILABLE, SimulatedCase   # noqa: E402
from src.agent.config import AgentConfig, EnvironmentConfig, SimulationConfig   # noqa: E402
from src.agent.peas import PEAS                                  # noqa: E402
from src.agent.report import build_final_report                  # noqa: E402
from src.agent.scenarios import SCENARIOS, scenario_dict         # noqa: E402
from src.agent.simulation import Simulation, run_case            # noqa: E402

st.set_page_config(page_title="CXR-Triage Copilot: Simulated Agent", layout="wide")

STATUS_COLOURS = {"NEW": "#546e7a", "IN_ASSESSMENT": "#546e7a", "AWAITING_INFORMATION": "#f9a825",
                  "AWAITING_IMAGE_QUALITY_REVIEW": "#f9a825", "FLAGGED_FOR_REVIEW": "#ef6c00",
                  "PRIORITIZED_FOR_REVIEW": "#c62828", "ROUTINE_REVIEW_QUEUE": "#2e7d32", "CLOSED": "#37474f"}
FIELD_LABELS = {"confusion": "New confusion", "resp_rate": "Respiratory rate (/min)", "systolic_bp": "Systolic BP (mmHg)",
                "diastolic_bp": "Diastolic BP (mmHg)", "spo2": "SpO2 (%)",
                "cannot_speak_full_sentences": "Cannot speak full sentences", "blue_or_pale_lips_skin": "Blue / pale lips or skin",
                "coughing_blood": "Coughing blood", "fainted_or_collapsed": "Fainted / collapsed"}
NUMERIC = {"resp_rate": (4.0, 80.0, 18.0), "systolic_bp": (40.0, 260.0, 120.0), "diastolic_bp": (20.0, 160.0, 78.0),
           "spo2": (50.0, 100.0, 97.0)}


@st.cache_resource
def get_copilot():
    return build_copilot()


def badge(text: str, colour: str) -> str:
    return (f"<span style='background:{colour};color:white;padding:3px 10px;border-radius:12px;"
            f"font-weight:600;font-size:0.85rem'>{text}</span>")


def simulated_banner(imaging_source: str | None):
    if imaging_source == "model":
        st.success("Imaging: REAL DenseNet121 inference on the uploaded image. Patient details: SIMULATED.")
    else:
        st.warning("SIMULATED case: synthetic patient and synthetic model output (not produced by DenseNet121).")


# ------------------------------------------------------------------------------------------------------------------
# Sidebar: system and configuration
# ------------------------------------------------------------------------------------------------------------------
cp = get_copilot()
with st.sidebar:
    st.subheader("System")
    st.write("Imaging model:", "loaded (real inference available)" if cp.imaging_model else "not loaded (simulated outputs only)")
    st.write("Explainer:", getattr(cp.llm, "name", "template (offline)"))
    st.subheader("Simulation settings")
    max_cycles = st.slider("Maximum cycles", 1, 20, 12, help="Safety stop: the loop ends here even if not terminal.")
    delay = st.slider("Response delay (WAIT steps)", 1, 5, 1, help="How long the simulated ward takes to answer a request.")
    max_waits = st.slider("Max consecutive WAITs before giving up", 1, 6, 3)
    rule_out_mode = st.selectbox("Imaging rule-out check", ["validated_operating_point", "argmax_only"],
                                 help="validated_operating_point: P(normal) must reach the operating point chosen on the "
                                      "validation set. argmax_only: Normal just has to be the most likely class.")
    st.caption(DISCLAIMER)


def sim_config() -> SimulationConfig:
    return SimulationConfig(max_cycles=max_cycles, environment=EnvironmentConfig(response_delay=delay),
                            agent=AgentConfig(rule_out_mode=rule_out_mode, max_consecutive_waits=max_waits))


# ------------------------------------------------------------------------------------------------------------------
# Custom-case form (used by the simulation tab and the real X-ray tab)
# ------------------------------------------------------------------------------------------------------------------
def case_form(prefix: str, with_imaging: bool) -> dict:
    c1, c2 = st.columns(2)
    age = c1.number_input("Age", 0, 120, 55, key=f"{prefix}_age")
    symptoms = c2.text_input("Symptoms (comma separated, context only)", "cough, fever", key=f"{prefix}_sym")
    st.markdown("**Clinical information.** *Known* = available now. *Missing (obtainable)* = the agent can request it "
                "and the environment will answer with the value. *Missing (unavailable)* = the request will fail.")
    clinical, hidden = {}, {}
    for f in CLINICAL_FIELDS:
        cols = st.columns([1.4, 1.2])
        mode = cols[0].selectbox(FIELD_LABELS[f], ["Known", "Missing (obtainable)", "Missing (unavailable)"],
                                 key=f"{prefix}_{f}_mode")
        if f in NUMERIC:
            lo, hi, default = NUMERIC[f]
            val = cols[1].number_input("value", lo, hi, default, key=f"{prefix}_{f}_val",
                                       disabled=mode == "Missing (unavailable)")
        else:
            val = cols[1].selectbox("value", ["No", "Yes"], key=f"{prefix}_{f}_val",
                                    disabled=mode == "Missing (unavailable)") == "Yes"
        if mode == "Known":
            clinical[f] = val
        elif mode == "Missing (obtainable)":
            hidden[f] = val
        else:
            hidden[f] = UNAVAILABLE
    d = {"case_id": f"SIM-CUSTOM-{prefix.upper()}", "title": "Custom simulated case", "age": int(age),
         "description": "Custom case created in the demo (SIMULATED).",
         "symptoms": [s.strip() for s in symptoms.split(",") if s.strip()], "clinical": clinical, "hidden": hidden}
    if with_imaging:
        st.markdown("**SIMULATED model output** (not DenseNet121). Calibration is applied by the agent.")
        c1, c2 = st.columns(2)
        pn = c1.slider("P(Normal)", 0.0, 1.0, 0.70, 0.01, key=f"{prefix}_pn")
        po = c2.slider("P(Lung Opacity)", 0.0, 1.0 - pn, min(0.10, 1.0 - pn), 0.01, key=f"{prefix}_po")
        d["p_raw"] = [round(pn, 4), round(1 - pn - po, 4), round(po, 4)]
        st.caption(f"P(No Lung Opacity / Not Normal) = {d['p_raw'][1]:.2f}")
        c1, c2, c3 = st.columns(3)
        v = c1.selectbox("View", ["unknown", "AP", "PA"], key=f"{prefix}_view")
        d["view"] = None if v == "unknown" else v
        vr = c2.selectbox("View if requested", ["not recorded", "AP", "PA"], key=f"{prefix}_viewreq")
        d["view_on_request"] = None if vr == "not recorded" else vr
        q = c3.selectbox("Image quality", ["adequate", "poor"], key=f"{prefix}_q")
        d["image_quality"] = {"status": q, "issues": ["quality problem set in the custom case"] if q == "poor" else []}
        if q == "poor" and st.checkbox("Quality review produces a repeat image", True, key=f"{prefix}_rep"):
            d["quality_review_outcome"] = {"repeat_acquired": True, "p_raw": d["p_raw"], "view": d["view"],
                                           "note": "Repeat image acquired with adequate quality (same SIMULATED output)."}
    return d


# ------------------------------------------------------------------------------------------------------------------
# Rendering one cycle / a whole episode
# ------------------------------------------------------------------------------------------------------------------
def render_control_panel(rec: dict):
    s, d, p = rec["state"], rec["decision"], rec["percept"]
    st.markdown(f"### Cycle {rec['cycle']} &nbsp; {badge(p['status'], STATUS_COLOURS.get(p['status'], '#546e7a'))}",
                unsafe_allow_html=True)
    st.markdown(f"**Current goal:** {d['goal']}")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**1. Percept (what the sensors delivered)**")
        img = s["imaging"]
        st.markdown(f"- Imaging source: *{img['source_label']}*\n"
                    f"- Calibrated P(Normal) {img['p_normal']:.0%} · P(Not Normal) {img['p_not_normal']:.0%} · "
                    f"P(Opacity) {img['p_opacity']:.0%}\n"
                    f"- Predominant pattern: **{img['predicted_class']}** · view: **{img['view'] or 'UNKNOWN'}** · "
                    f"quality: **{img['quality']['status']}**\n"
                    f"- Age {s['patient']['age']}; symptoms: {', '.join(s['patient'].get('symptoms', [])) or 'none recorded'}\n"
                    f"- New information this cycle: {', '.join(p['new_information']) or 'none'}")
        known = {FIELD_LABELS[k]: v for k, v in s["clinical_inputs"].items() if v is not None}
        st.caption("Known clinical values: " + (", ".join(f"{k}: {v}" for k, v in known.items()) or "none"))
        if p["last_action_feedback"]:
            st.caption("Feedback on last action: " + p["last_action_feedback"]["message"])
    with c2:
        st.markdown("**2. Internal state (the agent's model of the case)**")
        st.markdown(
            f"- CRB-65 (known items): **{s['clinical']['crb65']['score']}** · red flags: "
            f"**{len(s['clinical']['red_flags'])}**\n"
            f"- Missing & obtainable: {', '.join(s['missing_fields']) or 'none'}\n"
            f"- Requested so far: {', '.join(s['requested_fields']) or 'none'}\n"
            f"- Unavailable: {', '.join(s['unavailable_fields'] + s['unanswered_fields']) or 'none'}\n"
            f"- Awaiting a response: {'yes' if s['awaiting'] else 'no'} · human review requested: "
            f"{'yes' if s['human_review_requested'] else 'no'}\n"
            f"- Rule-out: {s['imaging']['rule_out']['basis']}")
        for c in s["conflicts"]:
            st.warning("Conflict: " + c)
        for r in s["clinical_urgent_reasons"]:
            st.error(r)
    st.markdown("**3. Actions considered** (applicable actions compete on utility; the highest wins)")
    st.dataframe([{"action": c["action"], "applicable": "yes" if c["applicable"] else "no",
                   "utility": str(c["utility"]) if c["utility"] is not None else "-", "why": c["reason"]}
                  for c in d["considered"]], hide_index=True, width="stretch")
    st.markdown(f"**4. Selected action:** `{d['action_text']}`")
    st.info(d["rationale"])
    st.markdown(f"**5. Next:** {d['expected_next']}")


def render_env_change(rec: dict):
    st.markdown("**Environment before → after this action**")
    c1, c2, c3 = st.columns([1, 1, 1.2])
    keys = ["time", "status", "view", "image_quality", "missing", "pending_requests", "unavailable",
            "human_review_requested", "priority", "queue_position"]
    c1.caption("Before")
    c1.json({k: rec["env_before"][k] for k in keys}, expanded=False)
    c2.caption("After")
    c2.json({k: rec["env_after"][k] for k in keys}, expanded=False)
    c3.caption("What changed")
    for ch in rec["changes"] or ["(nothing visible changed)"]:
        c3.markdown(f"- {ch}")
    resp = rec["feedback"].get("responses") or []
    c3.markdown(f"**Environment response:** {rec['feedback']['message']}" + ("  \n" + "  \n".join(resp) if resp else ""))
    c3.caption("Review queue: " + " → ".join(rec["env_after"]["queue"]))


def render_timeline(result: dict):
    st.markdown("### Agent action timeline")
    st.dataframe([{"Cycle": t["cycle"], "Percept": t["percept"], "Decision": t["decision"], "Action": t["action"],
                   "Environment response": t["environment_response"]} for t in result["timeline"]],
                 hide_index=True, width="stretch")


def render_summary(result: dict, report: dict | None):
    perf = result["performance"]
    st.markdown("### Final simulation summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cycles", result["cycles"])
    c2.metric("Final disposition", (perf["final_disposition"] or "none").replace("_", " ").title())
    c3.metric("Performance score", perf["total"])
    c4.metric("Safety constraints", "respected" if perf["safety_respected"] else "VIOLATED")
    st.markdown(f"**Why it terminated:** {result['termination_reason']}  \n**Actions taken:** "
                + " → ".join(f"`{a.split('(')[0]}`" for a in result["actions"]))
    for v in perf["safety_violations"]:
        st.error(v)
    c1, c2 = st.columns(2)
    c1.caption("Initial case state")
    c1.json({k: result["initial_state"][k] for k in ("status", "clinical", "missing", "view", "image_quality", "p_raw")},
            expanded=False)
    c2.caption("Final case state")
    c2.json({k: result["final_state"][k] for k in ("status", "clinical", "missing", "view", "image_quality", "p_raw",
                                                   "human_review_requested", "priority", "queue_position")}, expanded=False)
    with st.expander("Performance measure breakdown (simulation score, NOT clinical accuracy)"):
        st.dataframe(perf["items"], hide_index=True, width="stretch")
    if report:
        st.markdown("### Human-review report")
        st.caption(f"Written by: {report['explanation_source']} · passed the safety verifier · the LLM never chose an action")
        if report.get("fallback_reason"):
            st.warning(f"LLM not used ({report['fallback_reason']['code']}): {report['fallback_reason']['message']}")
        if report.get("plain_steps"):
            st.markdown("**What the assistant did, in simple words**")
            for i, s in enumerate(report["plain_steps"], 1):
                st.markdown(f"{i}. {s}")
        st.markdown("**For the clinician**  \n" + report["explanation"]["clinician_summary"])
        st.markdown("**For the patient**  \n" + report["explanation"]["patient_explanation"])
        if report.get("heatmap_png_base64"):
            st.image(base64.b64decode(report["heatmap_png_base64"]), width=300,
                     caption="Grad-CAM: area the model focused on. Approximate; NOT the location of disease and not proof "
                             "of the model's reasoning.")
        with st.expander("Retrieved knowledge cards (RAG) and sources"):
            for c in report["cards"]:
                st.markdown(f"**[{c['id']}]** {c['title']} - [{c['source_name']}]({c['source_url']})  \n*{c['why']}*")


# ------------------------------------------------------------------------------------------------------------------
st.title("CXR-Triage Copilot · Simulated Rational Agent")
st.caption("AI course project + ML portfolio: DenseNet121 chest X-ray model, sourced clinical rules, RAG and an "
           "explain-only LLM, driven by ONE simulated intelligent agent. " + DISCLAIMER)
tab_over, tab_peas, tab_sim, tab_real, tab_bench = st.tabs(
    ["Overview", "PEAS", "Agent simulation", "Real X-ray + agent", "Scenario benchmark"])

with tab_over:
    st.markdown("""
#### What the project does
A chest X-ray is analysed by a DenseNet121 model (three classes: *Normal*, *No Lung Opacity / Not Normal*, *Lung Opacity*).
A **simulated software agent** then manages the case in a virtual clinical workflow: it checks what is known and what is
missing, asks for information, asks for an image-quality review, flags or prioritises the case for a clinician, and closes it.

#### What is an intelligent agent?
Anything that **perceives** its environment through sensors and **acts** on it through actuators, choosing actions that
are expected to do well on a **performance measure** (Russell & Norvig). Here the agent is software and the environment is
simulated.

#### Why simulate it?
A real hospital system cannot be used for a course project, and patient safety forbids experimenting on one. A simulation
lets us create the hard situations on purpose (missing data, poor images, conflicting evidence) and check that the
agent behaves rationally in every one, reproducibly.

#### How it works
```
SIMULATED CLINICAL ENVIRONMENT  (patient record, hidden answers, X-ray output, queue, time)
        │ percept
        ▼
PERCEPTION ──► INTERNAL STATE ──► RATIONAL AGENT (preconditions + utilities) ──► ACTION
        ▲                                                                       │ actuator
        └────────── new percept ◄── ENVIRONMENT UPDATE ◄────────────────────────┘
```
* **Imaging is evidence, not urgency.** No model probability can make a case urgent; urgency comes only from sourced
  clinical rules (BTS / NICE CRB-65, SpO2 below 92%, NHS emergency signs).
* **Unknown is never normal.** Missing information is requested or blocks the routine path.
* **The LLM only explains.** Action selection is deterministic code; explanations must pass a rule-based verifier.
""")

with tab_peas:
    st.markdown(f"**Agent:** {PEAS['agent']}")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### P · Performance measure")
        st.write(PEAS["performance_measure"]["summary"])
        for c in PEAS["performance_measure"]["criteria"]:
            st.markdown(f"- {c}")
        with st.expander("Scoring weights (configurable)"):
            st.json(PEAS["performance_measure"]["weights"])
        st.markdown("#### E · Environment")
        st.write(PEAS["environment"]["summary"])
        for c in PEAS["environment"]["contents"]:
            st.markdown(f"- {c}")
        st.dataframe([{"property": k, "value": v} for k, v in PEAS["environment"]["properties"].items()],
                     hide_index=True, width="stretch")
    with c2:
        st.markdown("#### A · Actuators (actions)")
        st.dataframe([{"action": k, "effect": v} for k, v in PEAS["actuators"].items()], hide_index=True,
                     width="stretch")
        st.markdown("#### S · Sensors (percepts)")
        for s in PEAS["sensors"]:
            st.markdown(f"- {s}")

with tab_sim:
    left, right = st.columns([1, 2.2])
    with left:
        options = list(SCENARIOS) + ["custom"]
        choice = st.selectbox("Scenario", options, format_func=lambda k: SCENARIOS[k]["title"] if k in SCENARIOS
                              else "Custom simulated case", key="scenario_choice")
        if choice == "custom":
            case_d = case_form("sim", with_imaging=True)
        else:
            base = scenario_dict(choice)
            st.markdown(f"*{base['description']}*")
            st.caption("Expected behaviour: " + base["expected_behaviour"])
            edited = st.text_area("Edit scenario (JSON)", json.dumps(base, indent=2), height=260, key=f"edit_{choice}")
            try:
                case_d = json.loads(edited)
            except json.JSONDecodeError as e:
                st.error(f"Invalid JSON: {e}")
                case_d = base
        b1, b2, b3 = st.columns(3)
        start = b1.button("Start / Reset", type="primary", width="stretch")
        step = b2.button("Step", width="stretch")
        run_all = b3.button("Run to end", width="stretch")
        if start or ((step or run_all) and "sim" not in st.session_state):
            try:
                st.session_state.sim = Simulation(SimulatedCase.from_dict(case_d), sim_config())
                st.session_state.pop("report", None)
            except (ValueError, TypeError) as e:
                st.error(f"Invalid case: {e}")
        sim = st.session_state.get("sim")
        if sim is not None:
            if step:
                sim.step()
            if run_all:
                sim.run()
            st.markdown(f"Case **{sim.case.case_id}** · cycle **{sim.cycle}** / {sim.config.max_cycles} · status "
                        + badge(sim.env.status.value, STATUS_COLOURS[sim.env.status.value]), unsafe_allow_html=True)
            if sim.done:
                st.success(f"Terminated: {sim.termination_reason}")
    with right:
        sim = st.session_state.get("sim")
        if sim is None:
            st.info("Choose a scenario and press **Start / Reset**, then **Step** through the perceive → decide → act loop, "
                    "or **Run to end**.")
        else:
            simulated_banner(sim.env.imaging.get("source"))
            if not sim.records:
                st.markdown("**Initial environment state** (nothing perceived yet)")
                st.json(sim.initial_snapshot, expanded=True)
            else:
                render_control_panel(sim.records[-1])
                render_env_change(sim.records[-1])
                result = sim.result()
                render_timeline(result)
                if sim.done:
                    if "report" not in st.session_state:
                        st.session_state.report = build_final_report(result, cp.retriever, llm=cp.llm)
                    render_summary(result, st.session_state.report)

with tab_real:
    if not cp.imaging_model:
        st.info("Model weights not found (models/densenet121_plain.pt or CXR_WEIGHTS). Real inference is disabled; the "
                "simulation tab still works with SIMULATED outputs.")
    else:
        st.markdown("Upload a chest X-ray. The **real DenseNet121 output** becomes the imaging evidence in the agent's "
                    "environment; the patient details below are SIMULATED.")
        up = st.file_uploader("Chest X-ray (DICOM preferred; PNG/JPEG accepted)", type=["dcm", "png", "jpg", "jpeg"])
        view_choice = st.selectbox("X-ray view (if not in the file)", ["From file / unknown", "AP", "PA"])
        with st.expander("Simulated patient details", expanded=True):
            real_case = case_form("real", with_imaging=False)
        if st.button("Analyse image and run the agent", type="primary", disabled=up is None):
            try:
                with st.spinner("Running DenseNet121 and the agent..."):
                    imaging = cp.analyse_image_for_agent(up.getvalue(), up.name,
                                                         view=None if view_choice.startswith("From") else view_choice)
                    case = SimulatedCase.from_dict({**real_case, "case_id": "SIM-UPLOAD-001",
                                                    "title": "Uploaded X-ray (simulated patient)"})
                    st.session_state.real_out = cp.run_agent(case, sim_config(), imaging=imaging)
            except (ValueError, TypeError, RuntimeError) as e:
                st.error(str(e))
        out = st.session_state.get("real_out")
        if out:
            img = out["simulation"]["final_agent_state"]["imaging"]
            simulated_banner("model")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("P(Normal)", f"{img['p_normal']:.0%}")
            c2.metric("P(Not Normal)", f"{img['p_not_normal']:.0%}")
            c3.metric("P(Lung Opacity)", f"{img['p_opacity']:.0%}")
            c4.metric("Predominant pattern", img["predicted_class"].split(" /")[0])
            st.caption(f"Calibrated probabilities. View: {img['view'] or 'unknown'}. Quality screen: "
                       f"{img['quality']['status']} {img['quality']['issues'] or ''}")
            for w in img["warnings"]:
                st.warning(w)
            render_timeline(out["simulation"])
            render_summary(out["simulation"], out["report"])

with tab_bench:
    st.markdown("Run every predefined SIMULATED scenario with the current settings and compare the agent's behaviour "
                "with the scenario author's expectation.")
    if st.button("Run all scenarios"):
        rows = []
        for sid in SCENARIOS:
            r = run_case(SimulatedCase.from_dict(scenario_dict(sid)), sim_config())
            p = r["performance"]
            rows.append({"scenario": SCENARIOS[sid]["title"], "cycles": r["cycles"],
                         "actions": " → ".join(a.split("(")[0] for a in r["actions"]),
                         "disposition": p["final_disposition"], "expected": SCENARIOS[sid].get("expected_disposition"),
                         "score": p["total"], "safety": "respected" if p["safety_respected"] else "VIOLATED"})
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption("Scores are a simulation performance measure for agent behaviour, not clinical accuracy.")
    with st.expander("Action repertoire"):
        for t in ActionType:
            st.markdown(f"- `{t.value}`: {ACTION_DESCRIPTIONS[t]}")
