"""REST API for the CXR-Triage Copilot (FastAPI).

Run:   uvicorn app.api:app --reload          then open http://127.0.0.1:8000/docs
Env:   CXR_WEIGHTS     path to densenet121_plain.pt   (default models/densenet121_plain.pt; if missing, only /v1/assess-probs works)
       GROQ_API_KEY    enables the Groq LLM explainer (without it, the verified template explainer is used)
       GROQ_MODEL      Groq model id (default openai/gpt-oss-120b)
       CXR_USE_LLM=0   force the template explainer even if a key is set
       CXR_EMBEDDER    tfidf (default) or minilm

Endpoints:
  GET  /health                      what is loaded
  --- v2: the simulated rational agent (the main workflow) ---
  GET  /v2/agent/peas               the PEAS description of the agent
  GET  /v2/agent/scenarios          predefined SIMULATED scenarios (editable dicts)
  POST /v2/agent/simulate           JSON: {scenario_id | case, max_cycles?, response_delay?, question?} -> full episode + report
  POST /v2/agent/simulate-image     multipart: file + case (JSON string) -> real DenseNet121 output feeds the agent
  --- v1: one-shot threshold triage (LEGACY, kept only to reproduce the reported notebook/test-set results) ---
  POST /v1/assess         multipart: file (DICOM/PNG/JPEG) + intake (JSON string) + optional view and question
  POST /v1/assess-probs   JSON: the 3 model probabilities instead of an image (testing, or a model served elsewhere)
"""
from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field, ValidationError

from src.agent.case import SimulatedCase
from src.agent.config import EnvironmentConfig, SimulationConfig
from src.agent.peas import PEAS
from src.agent.scenarios import list_scenarios, scenario_dict
from src.clinical.rules import Intake
from src.copilot.pipeline import PIPELINE_VERSION, Copilot

load_dotenv()
log = logging.getLogger("cxr")
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
DISCLAIMER = "Research prototype for decision support. Not a medical device; it does not diagnose or prescribe."


class IntakeIn(BaseModel):
    """Same fields as src.clinical.rules.Intake. Leave a field out (or null) when it is not known."""
    age: int = Field(..., ge=0, le=120)
    confusion: Optional[bool] = None
    resp_rate: Optional[float] = None
    systolic_bp: Optional[float] = None
    diastolic_bp: Optional[float] = None
    spo2: Optional[float] = None
    cannot_speak_full_sentences: Optional[bool] = None
    blue_or_pale_lips_skin: Optional[bool] = None
    coughing_blood: Optional[bool] = None
    fainted_or_collapsed: Optional[bool] = None

    def to_intake(self) -> Intake:
        try:
            return Intake(**self.model_dump())
        except (ValueError, TypeError) as e:          # range checks live in Intake, so there is one source of truth
            raise HTTPException(status_code=422, detail=str(e))


class ProbsIn(BaseModel):
    p_raw: list[float] = Field(..., min_length=3, max_length=3, description="softmax: Normal, Not Normal, Lung Opacity")
    view: Optional[Literal["AP", "PA"]] = None
    intake: IntakeIn
    question: Optional[str] = Field(None, max_length=500)


class SimulateIn(BaseModel):
    scenario_id: Optional[str] = Field(None, description="one of GET /v2/agent/scenarios; or give `case`")
    case: Optional[dict] = Field(None, description="a SimulatedCase as a dict (overrides scenario_id)")
    max_cycles: int = Field(12, ge=1, le=50)
    response_delay: int = Field(1, ge=1, le=10)
    question: Optional[str] = Field(None, max_length=500)


def _load_case(scenario_id, case) -> SimulatedCase:
    try:
        if case is not None:
            return SimulatedCase.from_dict(case)
        if scenario_id is None:
            raise ValueError("give scenario_id or case")
        return SimulatedCase.from_dict(scenario_dict(scenario_id))
    except (KeyError, ValueError, TypeError) as e:
        raise HTTPException(status_code=422, detail=str(e))


def build_copilot() -> Copilot:
    """Load what is available; never crash the server because an optional part is missing."""
    imaging = None
    weights = Path(os.environ.get("CXR_WEIGHTS", "models/densenet121_plain.pt"))
    if weights.exists():
        try:
            from src.imaging.model import ImagingModel
            imaging = ImagingModel(weights)
        except ImportError as e:                       # e.g. torch / opencv not installed: keep the rest working
            log.warning("Imaging model not loaded (%s): image upload is disabled", e)
    else:
        log.warning("No model weights at %s: image upload is disabled, /v1/assess-probs still works", weights)

    llm = None
    if os.environ.get("CXR_USE_LLM", "1") != "0" and os.environ.get("GROQ_API_KEY"):
        try:
            from src.copilot.explainer import GroqLLM
            llm = GroqLLM()
        except (ImportError, RuntimeError) as e:          # e.g. `groq` not installed: keep working with the template
            log.warning("Groq explainer not available (%s): using the verified template", e)

    retriever = None
    if os.environ.get("CXR_EMBEDDER", "tfidf") == "minilm":
        from src.rag.cards import load_cards
        from src.rag.embedders import MiniLMEmbedder
        from src.rag.retriever import Retriever
        retriever = Retriever(load_cards(), MiniLMEmbedder())
    return Copilot(imaging_model=imaging, llm=llm, retriever=retriever)


def create_app(copilot: Copilot | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.copilot = copilot or build_copilot()
        yield

    app = FastAPI(title="CXR-Triage Copilot", version=PIPELINE_VERSION, description=DISCLAIMER, lifespan=lifespan)

    @app.get("/health")
    def health():
        cp: Copilot = app.state.copilot
        return {"status": "ok", "imaging_model_loaded": cp.imaging_model is not None,
                "explainer": getattr(cp.llm, "name", "template"), "disclaimer": DISCLAIMER}

    @app.post("/v1/assess-probs")
    def assess_probs(body: ProbsIn):
        try:
            res = app.state.copilot.run_from_probs(body.p_raw, body.view, body.intake.to_intake(), body.question)
        except ValueError as e:                        # e.g. probabilities that do not sum to 1
            raise HTTPException(status_code=422, detail=str(e))
        return {**res, "disclaimer": DISCLAIMER}

    @app.post("/v1/assess")
    async def assess(file: UploadFile = File(...), intake: str = Form(..., description="Intake as a JSON string"),
                     view: Optional[str] = Form(None), question: Optional[str] = Form(None)):
        cp: Copilot = app.state.copilot
        if cp.imaging_model is None:
            raise HTTPException(status_code=503, detail="No model weights loaded; use /v1/assess-probs or set CXR_WEIGHTS")
        try:
            intake_obj = IntakeIn(**json.loads(intake)).to_intake()
        except (json.JSONDecodeError, ValidationError, TypeError) as e:
            raise HTTPException(status_code=422, detail=f"invalid intake: {e}")
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="file larger than 20 MB")
        if question and len(question) > 500:
            raise HTTPException(status_code=422, detail="question longer than 500 characters")
        try:
            res = cp.run_image(data, file.filename or "", intake_obj, view=view, question=question)
        except ValueError as e:                        # unreadable or too-small image
            raise HTTPException(status_code=422, detail=str(e))
        return {**res, "disclaimer": DISCLAIMER}

    # ------------------------------------------------------------------------------------------------------------
    # v2: simulated rational agent
    # ------------------------------------------------------------------------------------------------------------
    @app.get("/v2/agent/peas")
    def agent_peas():
        return PEAS

    @app.get("/v2/agent/scenarios")
    def agent_scenarios():
        return {"scenarios": list_scenarios(), "note": "All scenarios are SIMULATED (synthetic patients and model outputs)."}

    @app.get("/v2/agent/scenarios/{scenario_id}")
    def agent_scenario(scenario_id: str):
        try:
            return scenario_dict(scenario_id)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))

    @app.post("/v2/agent/simulate")
    def agent_simulate(body: SimulateIn):
        case = _load_case(body.scenario_id, body.case)
        if case.p_raw is None:
            raise HTTPException(status_code=422, detail="case has no simulated p_raw; use /v2/agent/simulate-image")
        cfg = SimulationConfig(max_cycles=body.max_cycles, environment=EnvironmentConfig(response_delay=body.response_delay))
        out = app.state.copilot.run_agent(case, cfg, question=body.question)
        return {**out, "disclaimer": DISCLAIMER}

    @app.post("/v2/agent/simulate-image")
    async def agent_simulate_image(file: UploadFile = File(...),
                                   case: str = Form(..., description="SimulatedCase as a JSON string (p_raw is ignored)"),
                                   view: Optional[str] = Form(None), max_cycles: int = Form(12),
                                   question: Optional[str] = Form(None)):
        cp: Copilot = app.state.copilot
        if cp.imaging_model is None:
            raise HTTPException(status_code=503, detail="No model weights loaded; use /v2/agent/simulate or set CXR_WEIGHTS")
        try:
            case_dict = json.loads(case)
        except json.JSONDecodeError as e:
            raise HTTPException(status_code=422, detail=f"invalid case JSON: {e}")
        case_dict = {**case_dict, "p_raw": None, "synthetic": True}
        case_obj = _load_case(None, case_dict)
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="file larger than 20 MB")
        try:
            imaging = cp.analyse_image_for_agent(data, file.filename or "", view=view or case_dict.get("view"))
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))
        out = cp.run_agent(case_obj, SimulationConfig(max_cycles=max(1, min(max_cycles, 50))), imaging=imaging,
                           question=question)
        return {**out, "disclaimer": DISCLAIMER}

    return app


app = create_app()
