import json
import logging
from types import SimpleNamespace

import numpy as np
import pytest

from src.clinical.rules import Intake
from src.copilot.explainer import (LLMOutputError, build_prompt, check_groq_response, classify_llm_error, explain,
                                   parse_json, template_explanation)
from src.copilot.pipeline import Copilot, build_case
from src.copilot.verifier import verify
from src.rag.cards import load_cards
from src.rag.context import select_cards
from src.rag.embedders import TfidfEmbedder
from src.rag.retriever import Retriever

CONFIDENT_OPACITY = (0.02, 0.08, 0.90)


@pytest.fixture(scope="module")
def retriever():
    return Retriever(load_cards(), TfidfEmbedder())


def case_and_cards(retriever, p=CONFIDENT_OPACITY, view="AP", **intake):
    case = build_case(p, view, Intake(**{"age": 40, **intake}))
    return case, select_cards(case, retriever)


class FakeLLM:
    """Returns the given answers in order, and records the prompts it was sent."""
    name = "fake"

    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def __call__(self, system, prompt):
        self.prompts.append(prompt)
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a if isinstance(a, str) else json.dumps(a)


def valid_answer(case):
    lvl = case["final"]["label"]
    return {"clinician_summary": f"Final level {lvl} [levels-meaning].",
            "patient_explanation": f"Your result is {lvl} [levels-meaning]. A clinician decides any treatment [tool-limits-not-diagnosis].",
            "citations": ["levels-meaning", "tool-limits-not-diagnosis"]}


def test_no_llm_uses_template(retriever):
    case, cards = case_and_cards(retriever)
    r = explain(case, cards)
    assert r["source"] == "template" and verify(r["answer"], case, [c["id"] for c in cards])["ok"]


def test_valid_llm_answer_is_used(retriever):
    case, cards = case_and_cards(retriever)
    r = explain(case, cards, llm=FakeLLM(valid_answer(case)))
    assert r["source"] == "fake" and r["answer"] == valid_answer(case) and len(r["attempts"]) == 1


def test_rejected_answer_is_retried_with_feedback(retriever):
    case, cards = case_and_cards(retriever)
    bad = valid_answer(case)
    bad["patient_explanation"] += " Take amoxicillin 500 mg."
    llm = FakeLLM(bad, valid_answer(case))
    r = explain(case, cards, llm=llm)
    assert r["source"] == "fake" and len(r["attempts"]) == 2 and not r["attempts"][0]["ok"]
    assert "rejected by the safety checker" in llm.prompts[1] and "amoxicillin" in llm.prompts[1]


def test_two_rejections_fall_back_to_template(retriever):
    case, cards = case_and_cards(retriever)
    bad = valid_answer(case)
    bad["clinician_summary"] += " The final level is Routine."
    r = explain(case, cards, llm=FakeLLM(bad, bad))
    assert r["source"] == "template_fallback" and r["answer"] == template_explanation(case, cards)


def test_api_error_falls_back_to_template(retriever):
    case, cards = case_and_cards(retriever)
    r = explain(case, cards, llm=FakeLLM(RuntimeError("quota exceeded")))
    assert r["source"] == "template_fallback" and "quota" in r["attempts"][0]["error"]


def test_non_json_falls_back(retriever):
    case, cards = case_and_cards(retriever)
    r = explain(case, cards, llm=FakeLLM("Sure! Here is my answer.", "still not json"))
    assert r["source"] == "template_fallback"


def test_parse_json_handles_fences():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Here: {"a": 1} done') == {"a": 1}
    assert parse_json("no json") is None


def test_prompt_contains_only_allowed_cards_and_question_is_truncated(retriever):
    case, cards = case_and_cards(retriever)
    payload = json.loads(build_prompt(case, cards, "x" * 2000).split("\n\n", 1)[1])
    assert [c["id"] for c in payload["knowledge_cards"]] == [c["id"] for c in cards]
    assert len(payload["patient_question"]) == 500
    assert payload["case_facts"]["final_level"] == case["final"]["label"]


def test_template_always_passes_verifier(retriever):
    """Randomised: thousands of cases, the safe fallback must never fail its own checker."""
    rng = np.random.default_rng(7)
    for _ in range(1500):
        ob = lambda: rng.choice([None, True, False])
        kw = dict(confusion=ob(), cannot_speak_full_sentences=ob(), blue_or_pale_lips_skin=ob(),
                  coughing_blood=ob(), fainted_or_collapsed=ob())
        if rng.random() < 0.6:
            kw["resp_rate"] = float(rng.integers(8, 45))
        if rng.random() < 0.6:
            kw["systolic_bp"], kw["diastolic_bp"] = float(rng.integers(85, 180)), float(rng.integers(45, 80))
        if rng.random() < 0.5:
            kw["spo2"] = float(rng.integers(80, 101))
        case = build_case(rng.dirichlet([1, 1, 1]), rng.choice(["AP", "PA", None]),
                          Intake(age=int(rng.integers(0, 100)), **kw))
        cards = select_cards(case, retriever)
        assert verify(template_explanation(case, cards), case, [c["id"] for c in cards])["ok"]


# --------------------------------------------------------------------------------------------------------------
# Task A: the fallback must say WHY it happened
# --------------------------------------------------------------------------------------------------------------
class FakeAPIError(Exception):
    """Looks like google.genai.errors.APIError: has an integer .code."""

    def __init__(self, code, msg):
        super().__init__(f"{code} {msg}")
        self.code = code


def test_no_fallback_reason_when_llm_works_or_is_not_configured(retriever):
    case, cards = case_and_cards(retriever)
    assert explain(case, cards)["fallback_reason"] is None
    assert explain(case, cards, llm=FakeLLM(valid_answer(case)))["fallback_reason"] is None


def test_api_error_sets_fallback_reason_and_logs(retriever, caplog):
    case, cards = case_and_cards(retriever)
    with caplog.at_level(logging.WARNING, logger="cxr.explainer"):
        r = explain(case, cards, llm=FakeLLM(FakeAPIError(429, "RESOURCE_EXHAUSTED quota exceeded")))
    assert r["source"] == "template_fallback"
    assert r["fallback_reason"]["code"] == "quota" and "quota" in r["fallback_reason"]["message"].lower()
    assert r["attempts"][0]["error_code"] == "quota"
    assert any("quota" in rec.getMessage() for rec in caplog.records)


@pytest.mark.parametrize("exc, code", [
    (FakeAPIError(404, "NOT_FOUND models/gemini-9 is not found"), "model_not_found"),
    (FakeAPIError(429, "RESOURCE_EXHAUSTED"), "quota"),
    (FakeAPIError(400, "API key not valid. Please pass a valid API key."), "auth"),
    (FakeAPIError(403, "PERMISSION_DENIED"), "auth"),
    (FakeAPIError(503, "UNAVAILABLE model overloaded"), "server_unavailable"),
    (FakeAPIError(400, "INVALID_ARGUMENT unsupported schema"), "bad_request"),
    (TimeoutError("request timed out"), "network"),
    (ValueError("something odd"), "api_error"),
])
def test_classify_llm_error(exc, code):
    r = classify_llm_error(exc)
    assert r["code"] == code and r["message"] and type(exc).__name__ in r["detail"]


def _resp(text, finish="stop"):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish)])


def test_check_groq_response_detects_truncation_filter_and_empty():
    assert check_groq_response(_resp('{"a": 1}')) == '{"a": 1}'
    with pytest.raises(LLMOutputError) as e:
        check_groq_response(_resp('{"clinician_summary": "Final lev', "length"))
    assert e.value.code == "truncated"
    with pytest.raises(LLMOutputError) as e:
        check_groq_response(_resp("", "content_filter"))
    assert e.value.code == "blocked"
    with pytest.raises(LLMOutputError) as e:
        check_groq_response(_resp("   "))
    assert e.value.code == "empty_response"
    with pytest.raises(LLMOutputError) as e:
        check_groq_response(SimpleNamespace(choices=[]))
    assert e.value.code == "empty_response"


def test_truncated_output_is_reported_as_truncated(retriever):
    case, cards = case_and_cards(retriever)
    r = explain(case, cards, llm=FakeLLM(LLMOutputError("truncated", "finish_reason=MAX_TOKENS")))
    assert r["source"] == "template_fallback" and r["fallback_reason"]["code"] == "truncated"
    assert "GROQ_MAX_COMPLETION_TOKENS" in r["fallback_reason"]["message"]


def test_non_json_reason_is_invalid_json(retriever):
    case, cards = case_and_cards(retriever)
    r = explain(case, cards, llm=FakeLLM("Sure! Here is my answer.", "still not json"))
    assert r["fallback_reason"]["code"] == "invalid_json" and "still not json" in r["fallback_reason"]["detail"]
    assert r["attempts"][0]["json_ok"] is False


def test_verifier_rejection_reason_names_the_broken_rules(retriever):
    case, cards = case_and_cards(retriever)
    bad = valid_answer(case)
    bad["patient_explanation"] += " Take amoxicillin 500 mg."
    r = explain(case, cards, llm=FakeLLM(bad, bad))
    fb = r["fallback_reason"]
    assert r["source"] == "template_fallback" and fb["code"] == "verifier_rejected"
    assert "medicine" in fb["message"] and "dose" in fb["message"] and "amoxicillin" in fb["detail"]


def test_pipeline_and_json_expose_fallback_reason():
    cp = Copilot(llm=FakeLLM(FakeAPIError(429, "RESOURCE_EXHAUSTED quota")))
    res = cp.run_from_probs(CONFIDENT_OPACITY, "AP", Intake(age=40))
    assert res["explanation_source"] == "template_fallback" and res["fallback_reason"]["code"] == "quota"
    json.dumps(res["fallback_reason"])                                         # must be JSON-serialisable for the API
    assert Copilot().run_from_probs(CONFIDENT_OPACITY, "AP", Intake(age=40))["fallback_reason"] is None


class FakeGroqClient:
    """Stands in for groq.Groq: records the request and returns a canned chat-completion reply."""

    def __init__(self, content, finish="stop", error=None):
        self.calls, self._content, self._finish, self._error = [], content, finish, error
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        if self._error:
            raise self._error
        return _resp(self._content, self._finish)


class FakeGroqStatusError(Exception):
    """Shaped like groq.APIStatusError: the HTTP status is in `.status_code`."""

    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code


def test_groq_llm_request_uses_strict_schema_for_gpt_oss(monkeypatch):
    from src.copilot.explainer import GroqLLM
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    client = FakeGroqClient('{"x": 1}')
    llm = GroqLLM(client=client)
    assert llm.name == "groq:openai/gpt-oss-120b" and llm("SYS", "PROMPT") == '{"x": 1}'
    kw = client.calls[0]
    assert kw["messages"][0] == {"role": "system", "content": "SYS"} and kw["messages"][1]["content"] == "PROMPT"
    rf = kw["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["strict"] is True
    assert rf["json_schema"]["schema"]["additionalProperties"] is False
    assert set(rf["json_schema"]["schema"]["required"]) == {"clinician_summary", "patient_explanation", "citations"}


def test_groq_llm_other_models_use_json_mode_and_env_settings(monkeypatch):
    from src.copilot.explainer import GroqLLM
    monkeypatch.setenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    monkeypatch.setenv("GROQ_MAX_COMPLETION_TOKENS", "2048")
    client = FakeGroqClient("{}")
    llm = GroqLLM(client=client)
    llm("s", "p")
    assert client.calls[0]["response_format"] == {"type": "json_object"} and "reasoning_effort" not in client.calls[0]
    assert client.calls[0]["max_completion_tokens"] == 2048 and llm.name == "groq:llama-3.3-70b-versatile"


def test_groq_llm_needs_a_key(monkeypatch):
    from src.copilot.explainer import GroqLLM
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        GroqLLM()


@pytest.mark.parametrize("exc, code", [
    (FakeGroqStatusError(429, "rate_limit_exceeded: Rate limit reached"), "quota"),
    (FakeGroqStatusError(401, "invalid_api_key: Invalid API Key"), "auth"),
    (FakeGroqStatusError(404, "model_not_found: The model `x` does not exist"), "model_not_found"),
    (FakeGroqStatusError(503, "Service Unavailable"), "server_unavailable"),
    (FakeGroqStatusError(400, "json_validate_failed: Generated JSON does not match the expected schema"), "bad_request"),
])
def test_classify_groq_errors(exc, code):
    assert classify_llm_error(exc)["code"] == code


def test_groq_answer_goes_through_verifier_end_to_end(retriever):
    from src.copilot.explainer import GroqLLM
    case, cards = case_and_cards(retriever)
    good = json.dumps(valid_answer(case))
    r = explain(case, cards, llm=GroqLLM(client=FakeGroqClient(good)))
    assert r["source"] == "groq:openai/gpt-oss-120b" and r["fallback_reason"] is None
    r = explain(case, cards, llm=GroqLLM(client=FakeGroqClient(good, error=FakeGroqStatusError(503, "over capacity"))))
    assert r["source"] == "template_fallback" and r["fallback_reason"]["code"] == "server_unavailable"
    assert verify(r["answer"], case, [c["id"] for c in cards])["ok"]


def test_system_prompt_asks_for_plain_language():
    from src.copilot.explainer import SYSTEM_PROMPT
    assert "simple, everyday English" in SYSTEM_PROMPT and "jargon" in SYSTEM_PROMPT


# ----------------------------------------------------------------------------------------------------------------------
# Sentence format: level + emergency opening and citations are added by code, so a well-behaved LLM always passes
# ----------------------------------------------------------------------------------------------------------------------
def sentence_answer(cards):
    ids = [c["id"] for c in cards]
    return {"clinician_sentences": [{"text": "The result was driven by the case facts listed above.", "card_id": ""},
                                    {"text": "Some information may be missing and should be checked.", "card_id": ids[-1]}],
            "patient_sentences": [{"text": "A doctor will look at your case and decide the next steps.", "card_id": ids[0]},
                                  {"text": "This tool cannot say whether there is a chest infection; a doctor decides that.",
                                   "card_id": "tool-limits-not-diagnosis"}]}


def test_assembled_sentence_answers_pass_the_verifier_on_many_cases(retriever):
    from src.copilot.explainer import assemble_answer
    rng = np.random.default_rng(3)
    for _ in range(300):
        p = rng.dirichlet([1, 1, 1])
        intake = {"age": int(rng.integers(1, 95)), "spo2": float(rng.integers(85, 100)),
                  "coughing_blood": bool(rng.random() < 0.2), "resp_rate": float(rng.integers(10, 40))}
        case = build_case(p, rng.choice(["AP", "PA", None]), Intake(**intake))
        cards = select_cards(case, retriever)
        out = assemble_answer(sentence_answer(cards), case, [c["id"] for c in cards])
        check = verify(out, case, [c["id"] for c in cards])
        assert check["ok"], check["violations"]
        assert out["patient_explanation"].count(case["final"]["label"]) >= 1


def test_assemble_strips_model_brackets_and_keeps_standard_format(retriever):
    from src.copilot.explainer import assemble_answer
    case, cards = case_and_cards(retriever, coughing_blood=True)
    raw = sentence_answer(cards)
    raw["patient_sentences"][0]["text"] += " [made-up-card]"
    out = assemble_answer(raw, case, [c["id"] for c in cards])
    assert "made-up-card" not in out["patient_explanation"]
    assert out["patient_explanation"].startswith("Please get emergency help now")
    std = valid_answer(case)
    assert assemble_answer(std, case, []) is std


def test_groq_schema_restricts_card_ids_and_sentence_answer_passes(retriever):
    from src.copilot.explainer import GroqLLM
    case, cards = case_and_cards(retriever)
    client = FakeGroqClient(json.dumps(sentence_answer(cards)))
    r = explain(case, cards, llm=GroqLLM(client=client))
    assert r["source"].startswith("groq:") and r["fallback_reason"] is None
    schema = client.calls[0]["response_format"]["json_schema"]["schema"]
    enum = schema["properties"]["patient_sentences"]["items"]["properties"]["card_id"]["enum"]
    assert set(enum) == {c["id"] for c in cards} | {""}


def test_retry_prompt_contains_fix_hints(retriever):
    case, cards = case_and_cards(retriever)
    bad = sentence_answer(cards)
    bad["patient_sentences"].append({"text": "You have pneumonia.", "card_id": ""})
    llm = FakeLLM(bad, sentence_answer(cards))
    r = explain(case, cards, llm=llm)
    assert r["source"] == "fake" and len(r["attempts"]) == 2
    assert "How to fix it" in llm.prompts[1] and "have pneumonia" in llm.prompts[1]
