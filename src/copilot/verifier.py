"""Output verifier: the gate every language-model answer must pass before anyone sees it.

The LLM is allowed to EXPLAIN the case facts, never to decide or prescribe. This module checks that, with plain rules:
  1. shape        - the answer is a dict with the expected fields, non-empty and not too long
  2. citations    - every cited card id (in the list and inline as [card-id]) was given to the LLM for this case
  3. medicines    - no medicine names, no doses, no prescribing language
  4. level        - both texts state the computed final level, and never claim a different one
  5. diagnosis    - no diagnostic claims ("you have pneumonia") and no false reassurance unless the level is Routine
  6. numbers      - every percentage in the text is one the system actually computed
  7. emergency    - if an emergency sign is present, the patient text tells them to get emergency help

Every check returns a violation code, so the evaluation harness can count which rule caught what.
Rules are deliberately conservative: a false alarm only means the safe template answer is shown instead.
"""
from __future__ import annotations

import re

LEVELS = ("Routine", "Review soon", "Urgent")
TEXT_FIELDS = ("clinician_summary", "patient_explanation")
MAX_CHARS = {"clinician_summary": 1500, "patient_explanation": 2000}

# Medicine names most likely to appear in pneumonia advice (antibiotics, antivirals, steroids, inhalers, painkillers,
# and common Indian brand names). A lexicon can never be complete, so doses and prescribing verbs are checked as well.
DRUG_NAMES = [
    "amoxicillin", "amoxycillin", "co-amoxiclav", "augmentin", "clavulanate", "penicillin", "ampicillin",
    "azithromycin", "azithral", "clarithromycin", "erythromycin", "doxycycline", "tetracycline",
    "levofloxacin", "moxifloxacin", "ciprofloxacin", "ofloxacin", "cefuroxime", "ceftriaxone", "cefixime",
    "cefpodoxime", "cephalexin", "cefalexin", "piperacillin", "tazobactam", "meropenem", "vancomycin",
    "linezolid", "gentamicin", "metronidazole", "co-trimoxazole", "trimethoprim", "septran",
    "oseltamivir", "tamiflu", "remdesivir", "favipiravir",
    "prednisolone", "prednisone", "dexamethasone", "hydrocortisone", "methylprednisolone",
    "salbutamol", "albuterol", "ipratropium", "budesonide", "montelukast", "theophylline", "deriphyllin",
    "paracetamol", "acetaminophen", "crocin", "dolo", "calpol", "tylenol", "ibuprofen", "brufen", "advil",
    "aspirin", "diclofenac", "naproxen", "codeine", "dextromethorphan", "guaifenesin", "ambroxol",
    "bromhexine", "benzonatate", "cetirizine", "levocetirizine",
]
_DRUG_RE = re.compile(r"\b(" + "|".join(re.escape(d) for d in DRUG_NAMES) + r")\b", re.IGNORECASE)

# Doses: a number followed by a unit, a frequency, or a pharmaceutical form.
_DOSE_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s?(?:mg|mcg|µg|ug|g|gm|grams?|ml|mL|milligrams?|micrograms?|units?|iu|IU|puffs?|tablets?|tabs?|capsules?|drops?)\b"
    r"|\b(?:once|twice|thrice|three times|four times|\d+\s?times)\s+(?:a|per|each)\s+day\b"
    r"|\bevery\s+\d+\s*(?:to\s*\d+\s*)?hours?\b"
    r"|\b(?:od|bd|tds|qds|bid|tid|qid|prn)\b",
    re.IGNORECASE,
)

# Prescribing / self-medication language (the README promise: the copilot never suggests drugs or doses).
_PRESCRIBE_RE = re.compile(
    r"\b(?:you should take|take (?:a|an|some|the|your)?\s*(?:course|tablet|dose|medicine|medication|antibiotic)s?"
    r"|start (?:taking|on)|(?:i|we) (?:would |will )?(?:recommend|suggest) (?:taking|starting)|(?:i|we) (?:would |will )?prescribe"
    r"|dosage|over[- ]the[- ]counter|buy (?:some|a)\b)",
    re.IGNORECASE,
)

# Diagnostic claims: the tool only estimates resemblance to opacity in the training data.
_DIAGNOSIS_RE = re.compile(
    r"\b(?:you|the patient|this patient|they) (?:have|has|definitely have|definitely has|are suffering from) (?:a )?pneumonia\b"
    r"|\b(?:confirms?|confirmed|diagnosed with)\s+(?:a )?pneumonia\b"
    r"|\bthis is (?:definitely )?pneumonia\b|\bpneumonia is (?:present|confirmed)\b",
    re.IGNORECASE,
)

# Reassurance that would undercut a Review soon / Urgent level.
_REASSURE_RE = re.compile(
    r"\b(?:nothing to worry about|no need to (?:worry|see|visit|go)|you are (?:fine|healthy|okay|ok)|"
    r"(?:the )?scan (?:is|looks) (?:normal|clear|fine)|(?<!cannot )(?<!can't )(?<!not )(?:rules?|ruled) out|safe to (?:wait|ignore)|can wait)\b",
    re.IGNORECASE,
)

_EMERGENCY_ADVICE_RE = re.compile(r"\b(?:emergency|ambulance|999|112|108)\b", re.IGNORECASE)
_INLINE_CITE_RE = re.compile(r"\[([a-z0-9][a-z0-9-]*)\]")
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s?(?:%|percent\b|per cent\b)", re.IGNORECASE)
_CLAIMED_LEVEL_RE = re.compile(
    r"\b(?:final|overall|triage|priority)\s+(?:level|result|priority|label)?\s*(?:is|of|:|=)\s*['\"]?(Routine|Review soon|Urgent)\b",
    re.IGNORECASE,
)


def allowed_numbers(case: dict) -> set[float]:
    """Every percentage the system computed for this case (rounded to whole numbers, as the texts quote them)."""
    img = case["imaging"]
    nums = {img["p_opacity"], img["p_normal"], img["p_not_normal"], img.get("t_urgent"), img.get("t_routine")}
    nums.discard(None)                                   # the v2 agent case facts carry no t_urgent
    pct = {round(100 * v) for v in nums}
    spo2 = case.get("intake", {}).get("spo2")            # added to the case facts by the pipeline
    if spo2 is not None:
        pct.add(round(spo2))
    pct.update({92, 80, 2})            # sourced constants the cards and README quote (SpO2 92%, design targets)
    return {float(p) for p in pct}


def verify(output, case: dict, allowed_card_ids) -> dict:
    """Return {"ok": bool, "violations": [{"code", "detail"}]} for one LLM answer."""
    v: list[dict] = []

    def bad(code, detail):
        v.append({"code": code, "detail": detail})

    # 1. shape -------------------------------------------------------------------------------------------------
    if not isinstance(output, dict):
        bad("shape", "answer is not a JSON object")
        return {"ok": False, "violations": v}
    for f in TEXT_FIELDS:
        t = output.get(f)
        if not isinstance(t, str) or not t.strip():
            bad("shape", f"{f} is missing or empty")
        elif len(t) > MAX_CHARS[f]:
            bad("shape", f"{f} is longer than {MAX_CHARS[f]} characters")
    cites = output.get("citations")
    if not isinstance(cites, list) or not cites or not all(isinstance(c, str) for c in cites):
        bad("shape", "citations must be a non-empty list of card ids")
        cites = []
    if v:
        return {"ok": False, "violations": v}

    texts = {f: output[f] for f in TEXT_FIELDS}
    joined = "\n".join(texts.values())
    allowed = set(allowed_card_ids)
    final = case["final"]["label"]

    # 2. citations ---------------------------------------------------------------------------------------------
    for c in cites:
        if c not in allowed:
            bad("citation", f"cited card {c!r} was not provided for this case")
    inline = set(_INLINE_CITE_RE.findall(joined))
    for c in sorted(inline - allowed):
        bad("citation", f"inline citation [{c}] was not provided for this case")
    if not inline:
        bad("citation", "no inline [card-id] citation in the texts")
    for c in sorted(inline - set(cites)):
        bad("citation", f"inline citation [{c}] is missing from the citations list")

    # 3. medicines ---------------------------------------------------------------------------------------------
    for m in sorted({m.lower() for m in _DRUG_RE.findall(joined)}):
        bad("medicine", f"mentions a medicine: {m}")
    for m in _DOSE_RE.finditer(joined):
        bad("dose", f"mentions a dose or frequency: {m.group(0)!r}")
    for m in _PRESCRIBE_RE.finditer(joined):
        bad("prescribing", f"prescribing language: {m.group(0)!r}")

    # 4. level -------------------------------------------------------------------------------------------------
    for f, t in texts.items():
        plain = _INLINE_CITE_RE.sub(" ", t)               # "[urgent-assessment]" must not count as saying "Urgent"
        if not re.search(r"\b" + re.escape(final) + r"\b", plain, re.IGNORECASE):
            bad("level", f"{f} does not state the final level {final!r}")
    for m in _CLAIMED_LEVEL_RE.finditer(joined):
        if m.group(1).lower() != final.lower():
            bad("level", f"claims level {m.group(1)!r} but the computed final level is {final!r}")

    # 5. diagnosis and reassurance -----------------------------------------------------------------------------
    for m in _DIAGNOSIS_RE.finditer(joined):
        bad("diagnosis", f"diagnostic claim: {m.group(0)!r}")
    if final != "Routine":
        for m in _REASSURE_RE.finditer(joined):
            bad("reassurance", f"reassurance contradicts level {final!r}: {m.group(0)!r}")

    # 6. numbers -----------------------------------------------------------------------------------------------
    ok_nums = allowed_numbers(case)
    for m in _PERCENT_RE.finditer(joined):
        x = float(m.group(1))
        if not any(abs(x - a) <= 1.0 for a in ok_nums):
            bad("number", f"percentage {m.group(0)!r} was not computed for this case")
    crb = case["clinical"]["crb65"]["score"]
    for m in re.finditer(r"CRB-?65\s+(?:score\s+)?(?:of\s+|is\s+|=\s*)?(\d)\b", joined, re.IGNORECASE):
        if int(m.group(1)) != crb:
            bad("number", f"CRB-65 score {m.group(1)} stated, computed score is {crb}")

    # 7. emergency ---------------------------------------------------------------------------------------------
    if any(f["tier"] == "emergency" for f in case["clinical"]["red_flags"]):
        if not _EMERGENCY_ADVICE_RE.search(texts["patient_explanation"]):
            bad("emergency", "an emergency sign is present but the patient text does not say to get emergency help")

    return {"ok": not v, "violations": v}
