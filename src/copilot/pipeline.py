"""End-to-end copilot: image (or probabilities) + intake + optional question -> one auditable result.

    X-ray file --ImagingModel--> raw probabilities, view, Grad-CAM
    raw probabilities + view + intake --assess_case--> case facts (frozen policy, rules, escalate-only fusion)
    case facts --select_cards/add_question_cards--> allowed knowledge cards
    case facts + cards --explain--> verified clinician summary and patient explanation

Every result carries the versions and the reasons, so a reviewer can see exactly why a level was given.
"""
from __future__ import annotations

import base64
import time
import uuid
from dataclasses import asdict

from src.clinical.rules import Intake
from src.copilot.explainer import explain
from src.copilot.fusion import assess_case
from src.rag.cards import load_cards
from src.rag.context import add_question_cards, select_cards
from src.rag.embedders import TfidfEmbedder
from src.rag.retriever import Retriever

PIPELINE_VERSION = "1.0.0"
POLICY_VERSION = "triage_config_v2 (policy C, per-view thresholds, frozen before test)"   # v1 one-shot triage (legacy)
AGENT_POLICY_VERSION = "agent-demo-policy-1 (imaging = evidence; urgency only from sourced clinical rules)"


def build_case(p_raw, view, intake: Intake) -> dict:
    """assess_case plus the raw intake, which the verifier needs to check quoted numbers (e.g. SpO2)."""
    case = assess_case(p_raw, view, intake)
    case["intake"] = asdict(intake)
    return case


def resolve_view(header_view, user_view) -> tuple[str | None, list[str]]:
    """Prefer the DICOM header. If the header and the user disagree, trust neither: unknown -> strictest thresholds."""
    user_view = user_view.upper() if isinstance(user_view, str) and user_view.upper() in ("AP", "PA") else None
    if header_view and user_view and header_view != user_view:
        return None, [f"The view entered ({user_view}) disagrees with the file header ({header_view}), "
                      "so it was treated as unknown and the strictest thresholds were used."]
    return header_view or user_view, []


class Copilot:
    def __init__(self, imaging_model=None, llm=None, retriever: Retriever | None = None):
        self.imaging_model = imaging_model                    # None: only run_from_probs() works
        self.llm = llm                                        # None: template explanations (offline)
        self.retriever = retriever or Retriever(load_cards(), TfidfEmbedder())

    def _finish(self, case: dict, question: str | None, extra: dict) -> dict:
        cards = select_cards(case, self.retriever)
        cards = add_question_cards(cards, question, self.retriever)
        t0 = time.perf_counter()
        exp = explain(case, cards, llm=self.llm, question=question)
        return {
            "id": uuid.uuid4().hex[:12],
            "versions": {"pipeline": PIPELINE_VERSION, "policy": POLICY_VERSION,
                         "explainer": exp["source"]},
            "final": case["final"],
            "case": case,
            "cards": cards,
            "explanation": exp["answer"],
            "explanation_source": exp["source"],
            "explanation_attempts": exp["attempts"],
            "fallback_reason": exp["fallback_reason"],      # None, or why the configured LLM was not used
            "explain_seconds": round(time.perf_counter() - t0, 3),
            **extra,
        }

    def run_from_probs(self, p_raw, view, intake: Intake, question: str | None = None) -> dict:
        """For testing and for callers that run the model elsewhere: start from the 3 softmax probabilities."""
        return self._finish(build_case(p_raw, view, intake), question, {"warnings": [], "heatmap_png_base64": None})

    def run_image(self, data: bytes, filename: str, intake: Intake, view: str | None = None,
                  question: str | None = None) -> dict:
        if self.imaging_model is None:
            raise RuntimeError("no imaging model loaded")
        from src.imaging.model import overlay_png              # needs cv2 only, but keep torch-free imports lazy
        res = self.imaging_model.analyse(data, filename)
        final_view, view_warnings = resolve_view(res["view"], view)
        case = build_case(res["p_raw"], final_view, intake)
        heat = None
        if case["heatmap_allowed"]:                            # Grad-CAM audit: show only for Urgent imaging results
            heat = base64.b64encode(overlay_png(res["image_256"], res["cam"])).decode("ascii")
        return self._finish(case, question, {"warnings": res["warnings"] + view_warnings,
                                             "image_format": res["format"], "heatmap_png_base64": heat})

    # ----------------------------------------------------------------------------------------------------------
    # v2: the simulated rational agent
    # ----------------------------------------------------------------------------------------------------------
    def analyse_image_for_agent(self, data: bytes, filename: str, view: str | None = None) -> dict:
        """Real DenseNet121 inference -> the raw imaging output the agent's environment holds (source = 'model')."""
        if self.imaging_model is None:
            raise RuntimeError("no imaging model loaded")
        from src.imaging.assessment import assess_quality
        from src.imaging.model import overlay_png
        res = self.imaging_model.analyse(data, filename)
        final_view, view_warnings = resolve_view(res["view"], view)
        return {"p_raw": res["p_raw"], "view": final_view, "source": "model",
                "quality": res.get("quality") or assess_quality(res["image_256"]),
                "warnings": res["warnings"] + view_warnings, "format": res["format"],
                "heatmap_png_base64": base64.b64encode(overlay_png(res["image_256"], res["cam"])).decode("ascii")}

    def run_agent(self, case, config=None, imaging: dict | None = None, question: str | None = None) -> dict:
        """Run one full simulated episode and attach the verified, explain-only final report."""
        from src.agent.report import build_final_report
        from src.agent.simulation import run_case
        result = run_case(case, config, imaging=imaging)
        report = build_final_report(result, self.retriever, llm=self.llm, question=question)
        heat = imaging.get("heatmap_png_base64") if imaging else None
        report["heatmap_png_base64"] = heat if (heat and report["case_facts"]["heatmap_allowed"]) else None
        return {"id": uuid.uuid4().hex[:12],
                "versions": {"pipeline": PIPELINE_VERSION, "agent_policy": AGENT_POLICY_VERSION,
                             "explainer": report["explanation_source"]},
                "simulation": result, "report": report}