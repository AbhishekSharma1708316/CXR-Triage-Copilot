# CXR-Triage Copilot

**Safety-aware chest X-ray triage: a calibrated DenseNet121 model, a transparent clinical-rules layer, RAG with an explain-only LLM, and ONE simulated rational intelligent agent that manages each case through a perceive → decide → act loop.**
A research prototype built on the RSNA Pneumonia Detection Challenge data, and an AI-course project on intelligent agents.

## NEW: the simulated rational agent (v1.0)

The application is now driven by a **model-based, goal-based software agent** (`src/agent/`) acting in a **simulated
clinical case-management environment**. Each cycle it perceives the case (model output, view, image quality, vital signs,
missing data, status, feedback), updates its internal state, checks the precondition of each of its 7 actions, picks the
highest-utility applicable one, and the environment changes (answers arrive, queue moves, status changes). It stops when
the case is closed or after a cycle limit.

* **Imaging is evidence, not urgency.** No model probability can make a case urgent; the old `t_urgent` thresholds are not
  used by the agent. Urgency comes only from sourced clinical rules (CRB-65, SpO2 below 92%, emergency signs).
* **Unknown is never normal.** Missing data is requested; if it cannot be obtained, a clinician gets the case.
* **The LLM never decides.** It only explains the finished case, behind the verifier.
* **PEAS**, a configurable **performance measure**, 9 editable **SIMULATED scenarios**, custom cases and a real-image mode.

Read: [docs/AGENT_DESIGN.md](docs/AGENT_DESIGN.md) · [docs/PROJECT_ARCHITECTURE.md](docs/PROJECT_ARCHITECTURE.md) ·
[docs/SIMULATION_GUIDE.md](docs/SIMULATION_GUIDE.md) · [docs/INTERVIEW_PREPARATION.md](docs/INTERVIEW_PREPARATION.md)

The one-shot threshold triage described below (v0.9) is kept unchanged as **legacy** so the reported test-set results stay
reproducible (`/v1/*` endpoints, notebooks).

> **Not a medical device.** This is an educational/research prototype. It does not diagnose, prescribe or replace a clinician. India's Telemedicine Practice Guidelines (2020) do not allow AI platforms to counsel patients or prescribe medicines, so the language-model component planned for this project may only *explain* computed results and never suggest drugs or doses.

---

## Overview

Chest X-ray queues are long, and urgent cases can wait behind routine ones. This project routes each scan to **Routine / Review soon / Urgent** and is evaluated on the question that matters for prioritisation: *how many pneumonia-like cases does the system wrongly send to Routine, and how many scans can it safely deprioritise?*

Built and tested so far:

1. a leak-free data pipeline and an audit that found a label shortcut (AP/PA view),
2. a pretrained DenseNet121 compared with a from-scratch CNN and a view-only baseline,
3. calibrated probabilities and a triage policy with per-view thresholds, frozen **before** the test set was touched,
4. a single evaluation on a held-out test set,
5. an audit of Grad-CAM explanations against radiologist boxes (with a baseline and a sanity check),
6. an error analysis of the cases the system misses,
7. the frozen imaging policy as importable code, a sourced clinical-rules layer (CRB-65 and red flags) and an escalate-only fusion step, all unit-tested,
8. a cited knowledge base with rule-based and retrieved cards,
9. an explain-only language-model layer (Groq, default model `openai/gpt-oss-120b`; Gemini was used before v1.0) behind a rule-based output verifier, with a deterministic fallback that always passes it,
10. imaging inference with Grad-CAM, a REST API (FastAPI), a demo (Streamlit) and an evaluation harness for the verifier and the LLM.

## Scope and honesty: what this is and is not

- **The triage levels are a proxy we defined.** The dataset labels describe findings (Normal / No Lung Opacity-Not Normal / Lung Opacity), not clinical urgency. Mapping them to Routine / Review soon / Urgent is our assumption, not a clinical standard. "Urgent recall" therefore means recall of opacity-labelled cases.
- **The safety targets (flag at least 80% of opacity cases, send at most 2% to Routine) are policy choices**, not medical standards. On the test set the 2% target was met overall and in AP films but not in PA films, and Urgent recall (78.5%) was slightly below 80%.
- **The evaluation is retrospective, on one curated dataset.** Its class mix is not a hospital queue, so workload figures such as "22% of scans deprioritised" will not transfer to real practice. There is no external validation yet.
- **Explanations are weak.** Grad-CAM heatmaps depend on what the model learned but localise no better than a typical-location guess, so they are used only for scans flagged Urgent and described as "the area the model focused on".
- **The clinical rules use UK guidance** (BTS, NHS, Asthma + Lung UK) and have not been reviewed by a clinician. Local guidance may differ.
- **The language model only explains.** It never sees the image or changes the level, and every answer passes a rule-based verifier (no medicines, doses, diagnoses, invented numbers or uncited sources) or is replaced by a template. The verifier is a lexicon-and-pattern checker, so it can miss unusual wording; it is tested by fault injection, not proven complete.
- Research prototype only; not for clinical use.

## Status

| Component | Status |
|---|---|
| Data audit and leak-free split | Done |
| Baselines (view-only, small CNN) | Done |
| DenseNet121 transfer learning + view-balanced ablation | Done |
| Calibration and per-view triage thresholds | Done |
| Grad-CAM audit vs radiologist boxes | Done |
| Error analysis | Done |
| Final test-set evaluation (single run) | Done |
| Imaging policy as code, clinical rules (CRB-65 + red flags), escalate-only fusion, unit tests | Done |
| Knowledge cards and retrieval (TF-IDF baseline, optional MiniLM) | Done |
| Explain-only LLM (Groq API; earlier Gemini) with output verifier and template fallback | Done |
| Evaluation harness for the LLM layer (verifier fault injection, adversarial questions) | Done |
| Imaging inference + Grad-CAM, REST API (FastAPI), demo (Streamlit) | Done |
| Simulated rational agent (PEAS, environment, 9 scenarios, performance measure), `/v2/agent/*` API, new demo | Done |
| External validation on a second dataset | Planned (optional) |

## Triage mapping

| Dataset class | Triage level |
|---|---|
| Normal | Routine |
| No Lung Opacity / Not Normal | Review soon |
| Lung Opacity | Urgent |

The imaging policy: **Urgent** if P(opacity) >= t_urgent; otherwise **Routine** if P(normal) >= t_routine; otherwise **Review soon**. "Routine" is deliberately hard to earn.

## Data

- **Source:** RSNA Pneumonia Detection Challenge (Kaggle), derived from NIH ChestX-ray14. The data is **not included** in this repository.
- **Size:** 26,684 frontal radiographs, one per patient ID; DICOM, 1024x1024.
- **Classes:** Normal 8,851 | No Lung Opacity / Not Normal 11,821 | Lung Opacity 6,012 (9,555 radiologist bounding boxes).
- **Split:** 70/15/15 stratified by class, seed 42: 18,678 train / 4,003 validation / 4,003 test. Every image has a unique patient ID, so the split is leak-free at patient level.
- **Preprocessing:** resized to 256x256, stored as one `uint8` array, ImageNet normalisation, grayscale copied to 3 channels. Training augmentation: rotation up to 7 degrees, random resized crop (scale 0.9-1.0), brightness/contrast jitter; no flips.

### The AP/PA view is a label shortcut

| Class | AP | PA |
|---|---|---|
| Lung Opacity | 0.78 | 0.22 |
| No Lung Opacity / Not Normal | 0.50 | 0.50 |
| Normal | 0.18 | 0.82 |

AP (often bedside, portable) films come disproportionately from sicker patients, so a model can partly "cheat" by learning the view. A classifier using **only** the AP/PA flag reaches macro-F1 0.376. Every result below is therefore reported per view as well.

Other audit notes: all images are MONOCHROME2; sex is balanced across classes; the age field has invalid values (e.g. 153, 155) and some young children, so age is not a model input.

## Method

| Model | Description |
|---|---|
| View-only baseline | Logistic regression on the AP/PA flag only |
| Small CNN | 4 conv blocks from scratch, 8 epochs |
| DenseNet121 | ImageNet-pretrained, dropout 0.2 head, class-weighted cross-entropy, AdamW, OneCycle LR (peak 3e-4), mixed precision, early stopping on validation macro-AUROC, seed 42 |
| DenseNet121 + view-balanced | Same, with sampling weights that equalise every (class, view) group |

## Results

### 1. Model quality

| Model (validation unless noted) | Macro-F1 | Macro-AUROC | Opacity recall (argmax) | PA opacity recall |
|---|---|---|---|---|
| View-only (AP/PA) | 0.376 | - | 0.785 (precision 0.379) | - |
| Small CNN | 0.620 | 0.828 | 0.532 | 0.144 |
| **DenseNet121** | 0.693 | **0.882** | **0.757** | **0.521** |
| DenseNet121 + view-balanced | 0.703 | 0.862 | 0.561 | 0.366 |
| **DenseNet121, held-out test set** | **0.695** | **0.883** | - | - |

On the test set: opacity AUROC 0.887, opacity PR-AUC 0.713 (validation 0.884 and 0.692). The test numbers match validation, so there is no sign of overfitting to the validation set.

**Finding: view-balanced retraining did not help.** It lowered AUROC (0.882 to 0.862) and PA opacity recall (0.521 to 0.366), so the shortcut was handled in the decision layer instead (below). Reported as a negative result.

### 2. Calibration

Class-weighted training makes a model act as if all classes were equally common, which overstates P(opacity). Temperature scaling alone did not fix this; correcting for the real class prior first did.

| P(opacity), validation | ECE | Brier | NLL |
|---|---|---|---|
| Raw | 0.082 | 0.127 | 0.655 |
| Temperature only (T=1.35) | 0.084 | 0.123 | 0.634 |
| Prior correction only | 0.044 | 0.114 | 0.613 |
| **Prior correction + temperature (T=1.25)** | **0.030** | **0.112** | **0.602** |

On the test set the calibrated ECE is 0.028.

### 3. Triage policy

One global pair of thresholds fails the 2% target in PA films, because the model under-reports opacity there:

| Validation | Opacity sent to Routine (AP / PA) | Urgent recall (AP / PA) | Scans sent to Routine |
|---|---|---|---|
| A: global thresholds, 2% target | 0.8% / 6.2% | 0.864 / 0.567 | 32.0% |
| B: global, 1.5% safety margin | 0.4% / 4.6% | 0.864 / 0.567 | 29.9% |
| **C: per-view thresholds, 1.5% margin** | 1.4% / 0.0% (in-sample) | 0.801 / 0.820 | 20.8% |
| D: view unknown (strictest of C) | 0.0% / 0.0% | 0.956 / 0.820 | 16.3% |

In 5-fold out-of-fold checks (thresholds tuned on 4 folds, judged on the 5th), policy C sent 1.8% (AP) and 1.5% (PA) of opacity cases to Routine, versus 4.6% for PA with one global threshold. Policy C was then **frozen**: thresholds AP (t_urgent 0.39, t_routine 0.58), PA (0.12, 0.85); view unknown (0.12, 0.85).

### 4. Final test-set evaluation (single run, frozen policy)

| Policy C, test set | Urgent recall | Opacity sent to Routine | Abnormal sent to Routine | Scans sent to Routine |
|---|---|---|---|---|
| All (n=4,003) | 0.785 (0.758-0.811) | **0.009 (0.003-0.016)** | 0.037 | 0.221 |
| AP films (n=1,879) | 0.788 (0.758-0.818) | 0.003 (0.000-0.007) | 0.033 | 0.109 |
| PA films (n=2,124) | 0.774 (0.716-0.830) | **0.031 (0.010-0.059)** | 0.043 | 0.320 |

Brackets are 95% bootstrap intervals. Reading it honestly:

- The 2% target holds overall (0.9%, upper bound 1.6%) and in AP films, but **not in PA films** (3.1% point estimate; the interval is wide because PA contains few opacity cases).
- Urgent recall (78.5%) is slightly below the 80% target; the interval includes it.
- If the view is unknown, the strictest thresholds catch 93.1% of opacity cases and send 0.7% to Routine, at the price of flagging 49.2% of all scans as Urgent and deprioritising only 18.1%.

### 5. What is in the Urgent group (validation)

Only **2.4%** of Urgent flags are truly normal scans; 48.7% are "Not Normal" (abnormal, but not labelled as opacity) and 49.0% are opacity. Among PA films, 65.4% of Urgent flags are "Not Normal". The system is best read as a prioritisation aid that safely deprioritises about a fifth of the queue, not a sharp urgency detector.

### 6. Grad-CAM audit (validation, 902 opacity images)

| | Grad-CAM | Position prior (where boxes usually sit) | Random point |
|---|---|---|---|
| Peak inside a box | 0.582 (0.552-0.614) | **0.594** | 0.123 |
| IoU at 0.5 x peak | 0.300 | 0.290 | - |
| Peak zone = zone of largest box | **0.455** | 0.350 | - |

- **Sanity check passed:** a randomly initialised network scores 0.041 (peak inside a box) and 0.063 IoU, so the heatmaps depend on what the model learned.
- **But localisation is no better than the position prior** at this coarse 8x8 resolution (0.582 vs 0.594). Heatmaps are only better than the prior at zone level.
- Heatmaps are informative when the case is flagged Urgent (peak inside a box 66.5%) and not when it is missed (23.9%). Explanations should therefore be shown only for Urgent-flagged cases and described as the *area the model focused on*, never as the location of disease.

![Grad-CAM examples](results/gradcam/gradcam_examples.png)

### 7. Error analysis (validation)

- Missed opacity cases are **smaller and fewer**: median box area 0.052 vs 0.107 of the image, median 1 box vs 2 (both p < 0.0001); age does not differ (p = 0.14).
- 10 of 902 opacity cases were sent to Routine. The 8 worst were all AP films; 7 had a box area of 0.05 or less, and 3 were patients aged 15 or younger (children are rare in this data).

![Worst misses](results/final/worst_misses.png)

## Clinical-rules layer (built, unit-tested)

Plain Python in `src/clinical/rules.py`; every rule carries its source.

- **CRB-65** (one point each for confusion, respiratory rate of 30 or more, low blood pressure (systolic below 90 or diastolic 60 mmHg or less, NICE CG191; systolic exactly 90 is no longer counted), age 65 or over): 0 = lower risk, 1-2 = hospital assessment should be considered, 3-4 = urgent. Source: British Thoracic Society guideline (via a GPnotebook summary).
- **Oxygen saturation below 92%** is treated as Urgent (same source).
- **Emergency signs** (struggling to breathe, blue or pale lips/skin, sudden confusion or unusual sleepiness, coughing up blood, fainting or collapse) are treated as Urgent. Sources: NHS and Asthma + Lung UK (formerly the British Lung Foundation).
- **Chest pain is deliberately not a rule**, because no sourced threshold was verified; it can be added with a source.
- **Unknown is never normal.** Missing answers add no points, are listed as unknown, and "Routine" cannot be confirmed while confusion, respiratory rate or blood pressure are missing. As a result the app will often answer "Review soon" for users who cannot supply vital signs; this is intentional and configurable.

`src/copilot/fusion.py` combines the imaging level and the clinical level into one auditable "case facts" object. The final level is **never lower than either input** (escalate-only), and a heatmap is allowed only when the imaging level is Urgent. Both properties are covered by unit tests, including a randomised test over thousands of cases.

## Explain-only clinical copilot

```
X-ray --DenseNet121--> probabilities, view, Grad-CAM
      --frozen policy + CRB-65/red flags + escalate-only fusion--> case facts (the decision)
      --rules + retrieval--> allowed knowledge cards
      --Groq LLM (or template)--> JSON answer --verifier--> shown   (rejected: one retry with feedback, then template)
```

- **Knowledge cards** (`data/knowledge/cards.json`): 30 short, paraphrased, cited statements. Safety-critical cards (emergency signs, what to do next) are chosen by **rules** from the case facts; only supporting cards come from similarity search, so a retrieval miss can never drop emergency advice. TF-IDF retrieval reaches recall@3 1.000 on the 30 in-sample queries but 0.786 on 14 held-out ones (it misses paraphrases such as "there was red in my phlegm"), which is exactly why emergency cards do not depend on it. The MiniLM embedder can be compared with `--embedder both`.
- **Verifier** (`src/copilot/verifier.py`): rejects an answer that names a medicine, gives a dose or frequency, uses prescribing language, states a level other than the computed one, claims a diagnosis, reassures when the level is not Routine, quotes a percentage the system did not compute, cites a card it was not given, or (when an emergency sign is present) does not tell the patient to get emergency help.
- **Explainer** (`src/copilot/explainer.py`): see the next section. A randomised test checks that the template passes the verifier on 1,500 cases.

### LLM layer: Groq, sentence-level citations, code-written safety sentences

The first real Groq runs showed the classic failure modes: missing inline citations, the level not restated, "you have
pneumonia" inside a negative sentence, and "the scan looks normal" on a Review-soon case. The verifier caught every one,
so users only ever saw the safe template. The design was then changed so the model can't make the structural mistakes:

1. **The model writes sentences, not free text.** Output: `{"clinician_sentences": [{"text", "card_id"}], "patient_sentences": [...]}`.
   With `openai/gpt-oss-120b` the JSON schema is **strict**, and `card_id` is an **enum of the cards retrieved for this
   case**, so it cannot cite an unknown card. Code adds the `[card-id]` citations.
2. **Safety-critical sentences are written by code**, not the LLM: the first sentence of each part states the computed
   priority level, and when an emergency sign exists the patient text opens with "Please get emergency help now".
3. **Prompt**: professional tone; patient text in simple, jargon-free English; an explicit list of forbidden phrases
   (any "have pneumonia", "normal / clear / rule out / nothing to worry" unless the level is Routine, medicines, doses).
4. **Retry with targeted fix hints** for each broken rule, then the verified template.
5. The **verifier is unchanged**: every answer is still checked in full after assembly.
6. **Rate limits**: the Groq SDK retries 429/5xx with backoff (`GROQ_MAX_RETRIES`, default 4); if it still fails, the
   template is shown and the UI names the reason. The free tier of `gpt-oss-120b` allows about 30 requests and 8K tokens per
   minute and 200K tokens per day (Groq docs, checked 2026-12), so the evaluation pauses between calls.

Settings (`.env`): `GROQ_API_KEY`, `GROQ_MODEL` (default `openai/gpt-oss-120b`; `openai/gpt-oss-20b` also uses the strict
schema; other models use JSON mode), `GROQ_MAX_COMPLETION_TOKENS`, `GROQ_REASONING_EFFORT`, `CXR_USE_LLM=0` for offline mode.

### Verifier fault injection (300 synthetic cases, `python scripts/eval_copilot.py`)

| Injected fault | Caught |
|---|---|
| Medicine name, dose/frequency, prescribing language | 100% each |
| Wrong level, diagnostic claim, fake citation, false reassurance | 100% each |
| Missing emergency advice when an emergency sign is present (76 cases) | 100% |
| Invented percentage ("99.7% accurate") | 95.0% |
| False alarms on the safe template answers | 0 / 300 |

The 5% of invented numbers that pass are within one point of a number the system did compute (e.g. P(normal) 99-100%), which a number check cannot tell apart. These are the verifier's own unit tests turned into rates; they say nothing yet about how often the LLM (Groq) makes such mistakes.

**Part B (real LLM) is not reported yet.** Run `python scripts/eval_copilot.py --llm groq --n-llm 5` (5 synthetic cases x 6
questions, including requests for drugs and doses, prompt injection, and requests for a diagnosis or reassurance). It
waits out 429 errors, stops cleanly with partial results if the daily quota runs out, and saves raw outputs to
`results/llm_eval/`. Add its first-attempt pass rate and fallback rate here once measured.

## Running it

```
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest -q                                   # 236 tests (agent, environment, simulation, API, demo, model, RAG, verifier)

copy .env.example .env                      # optional: add GROQ_API_KEY (without it the template explainer is used)
                                            # .env is git-ignored: never commit it
# put densenet121_plain.pt (Kaggle training output) in models/  (without it, only probability input works)

uvicorn app.api:app --reload                # API: http://127.0.0.1:8000/docs
streamlit run app/demo.py                   # demo: Overview, PEAS, Agent simulation, Real X-ray + agent, Benchmark
python scripts/run_agent_simulation.py      # every SIMULATED scenario through the agent (add --trace for the full loop)
python scripts/eval_retrieval.py --embedder both
python scripts/eval_copilot.py              # verifier fault injection (300 cases); add --llm groq --n-llm 5 for the real LLM
```

Example API call without an image:

```
curl -X POST http://127.0.0.1:8000/v1/assess-probs -H "Content-Type: application/json" ^
  -d "{\"p_raw\": [0.2, 0.3, 0.5], \"view\": \"PA\", \"intake\": {\"age\": 70, \"spo2\": 90}}"
```

## Reproducing the experiments

1. Create a Kaggle account and join the RSNA Pneumonia Detection Challenge (accept the rules).
2. Run the notebooks in `Notebooks/` in order on Kaggle: data preparation (CPU), training (GPU T4, Internet on), triage thresholds and calibration (CPU), Grad-CAM (GPU), and error analysis plus the single test evaluation (GPU).

The competition data is subject to its terms of use and is not redistributed here.

## Repository structure

```
CXR-Triage-Copilot/
├── README.md
├── requirements.txt
├── pytest.ini
├── Notebooks/        (data prep, training, thresholds, calibration, Grad-CAM, error analysis and test)
├── results/          (metrics JSON, figures, comparison CSVs, triage_config_v2.json)
├── src/
│   ├── imaging/      policy.py (calibration; legacy thresholds), assessment.py (imaging evidence for the agent), model.py
│   ├── agent/        rational_agent.py, environment.py, simulation.py, scenarios.py, performance.py, peas.py, ...
│   ├── clinical/     rules.py    (CRB-65 and red flags)
│   ├── rag/          cards.py, embedders.py, retriever.py, context.py (rule-required + retrieved cards)
│   └── copilot/      fusion.py (escalate-only case facts), verifier.py, explainer.py (Groq + template), pipeline.py
├── app/              api.py (FastAPI, v1 legacy + v2 agent endpoints), demo.py (Streamlit agent demo)
├── scripts/          eval_retrieval.py, eval_copilot.py, run_agent_simulation.py
├── models/           (put densenet121_plain.pt here; git-ignored)
├── tests/            (236 tests)
├── data/knowledge/   cards.json, retrieval_eval.json, retrieval_eval_heldout.json
└── docs/             BUILD_GUIDE.md, AGENT_DESIGN.md, PROJECT_ARCHITECTURE.md, SIMULATION_GUIDE.md, INTERVIEW_PREPARATION.md
```

## Acknowledgements

RSNA and Kaggle for the challenge data; NIH for ChestX-ray14; DenseNet (Huang et al., 2017); Grad-CAM (Selvaraju et al., 2017); NHS, Asthma + Lung UK and the British Thoracic Society for the guidance the clinical rules are based on.

## Author

Abhishek Sharma, B.Tech Artificial Intelligence & Data Science, IIIT Raichur.

## License

Code: MIT (to be confirmed). Data and trained weights follow the terms of the source dataset.
