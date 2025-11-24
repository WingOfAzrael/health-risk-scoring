# WhatsApp Health Conversation Triage 

This document explains the architecture, the scoring logic, and the HIV and mental health classifications. Everything in this system is engineered for determinism, reproducibility, and safety. Nothing here constitutes clinical advice. This is a solution levergaing AI for rapidity of building and classification.

---------------------------------------------------------------------

## 1. PURPOSE OF THIS SYSTEM

This project processes a text file containing multiple WhatsApp-style health conversations and produces three outputs:

1) Structured semantic extraction using an LLM (LLM = parser only).  
2) Deterministic 0–1 risk scores for:
   - General triage urgency
   - HIV acquisition
   - Mental health disorder risk  
3) High-level recommendations aligned with South African National Department of Health (NDoH) principles for:
   - HIV prevention / testing (HTS, PrEP, PEP)
   - Mental health stepped-care model (primary care → specialist → emergency)

The entire system is implemented as a single Python script (main.py) per the Build Directive.

---------------------------------------------------------------------

## 2. THE BUILD DIRECTIVE (WHAT IT IS)

The Build Directive is my personal engineering standard. It enforces:

- Deterministic logic  
- No probabilistic reliance on models  
- Explicit formulas and thresholds  
- LLM strictly for parsing (never decision-making)  
- Minimal files, minimal dependencies  
- Complete auditability and reproducibility  
- Environment-driven configuration  
- Transparent signal paths

Everything in this project was built according to this directive.

---------------------------------------------------------------------

## 3.  HIGH-LEVEL ARCHITECTURE

Raw WhatsApp text  
- Conversation splitting  
- LLM JSON classification  
- Deterministic scoring (0–1)  
- Triage mapping  
- NDoH-aligned recommendations  
- JSONL + CSV outputs

The LLM never produces any risk scores, never produces triage labels, and never produces recommendations. All decision and scoring logic is fully deterministic and implemented in Python.

---------------------------------------------------------------------

## 4. WHAT THE LLM DOES IN THIS IMPLEMENTATION

The LLM performs semantic extraction only.

It outputs these discrete, bounded fields:

- urgency_level (0–3)
- severity_level (0–3)
- red_flag_present (bool)
- duration_category (0–2)
- issue_type
- primary_complaint
- high_level_summary

HIV-specific:
- hiv_risk_level (0–3)
- hiv_risk_factors
- recent_high_risk_exposure (bool)

Mental health-specific:
- mh_risk_level (0–3)
- mh_red_flag_present (bool)
- mh_primary_concern

The LLM does NOT:
- diagnose
- provide medical advice
- choose thresholds
- compute scores
- make triage decisions
- generate treatment plans

This strict separation guarantees safety and deterministic behaviour.

---------------------------------------------------------------------

## 5. WHY EMBEDDINGS ARE NOT USED HERE

Embeddings create semantic fuzziness, non-deterministic similarity, and lack of auditability. In medical-adjacent classification this is unacceptable because it can create:

- false positives from semantic closeness
- false negatives from misinterpreted similarity
- unpredictable drift based on training data
- misclassification of risk

Embeddings are appropriate for:
- content search
- creative clustering
- topic grouping
- similarity ranking

They are inappropriate for:
- clinical or para-clinical risk scoring
- safety-sensitive classification

This assessment requires determinism. Therefore embeddings are intentionally excluded.

---------------------------------------------------------------------

## 6. Scoring Details: How the Scores Are Calculated

For each conversation, the LLM outputs a small, fixed schema:

- `urgency_level ∈ {0,1,2,3}`  
- `severity_level ∈ {0,1,2,3}`  
- `red_flag_present ∈ {false,true}`  
- `duration_category ∈ {0,1,2}`  
- plus some descriptive strings (`issue_type`, `primary_complaint`, `high_level_summary`)

These discrete values are turned into continuous scores in `[0, 1]` using simple, explicit formulas.

### 6.1 Normalized component scores

1. Urgency score:

    urgency_score = urgency_level / 3

   This maps 0–3 into 0.0–1.0.

2. Severity score:

    severity_score = severity_level / 3

3. Chronicity (duration) score:

    duration_category:
    - 0 = very short (hours–1 day)  
    - 1 = short (2–7 days)  
    - 2 = prolonged (>7 days)  

    chronicity_score = duration_category / 2

4. Red flag score:

    red_flag_score = 1 if red_flag_present else 0

Each of these is a linear, fully interpretable mapping from a small integer range into [0, 1].

### 6.2 Composite risk score

The composite risk score is a triage index, not a medical probability.

We define a base risk:

    risk_base = 0.5 * urgency_score
              + 0.3 * severity_score
              + 0.2 * red_flag_score

- Urgency carries the most weight (0.5)  
- Severity is important but slightly less (0.3)  
- Red flags act as a binary boost (0.2)

Then we add a mild adjustment for chronicity:

    risk_score = risk_base + 0.1 * chronicity_score

We clamp to [0, 1]:

- If risk_score > 1.0 → risk_score = 1.0  
- If risk_score < 0.0 → risk_score = 0.0  

This produces a bounded risk index that increases with urgency, severity, red flags, and chronicity in a monotonic, predictable way.

### 6.3 Self-care score

The self-care score is defined as:

    self_care_score = 1 - risk_score

This gives:

- high self_care_score when risk is low  
- low self_care_score when risk is high  

and ensures risk_score + self_care_score ≈ 1.

### 6.4 Triage bands from risk_score

The triage decision is mapped from risk_score and red_flag_present:

- If red_flag_present or risk_score ≥ 0.75 → `emergency`  
- Else if risk_score ≥ 0.50 → `urgent_clinic`  
- Else if risk_score ≥ 0.25 → `routine_gp`  
- Else → `self_care_possible`  

Each band has a static, conservative text explanation.  
At no point does the LLM generate the triage decision or advice text.

This architecture makes the scoring:

- deterministic  
- auditable  
- communicable to non-technical stakeholders  

---------------------------------------------------------------------

## 7. NDOH-Aligned Recommendations

The script produces high-level recommendations in two domains:

1) HIV (testing, PEP consideration, PrEP eligibility, routine HTS)  
2) Mental health (stepped care: self-care → PHC → specialist → emergency)

These recommendations are rule-based and align with core NDoH frameworks while remaining non-prescriptive.

HIV LOGIC:
- recent_high_risk_exposure == True triggers urgent PEP assessment logic  
- high hiv_risk_score triggers PrEP + immediate HTS  
- moderate hiv_risk_score triggers routine HTS  
- low hiv_risk_score triggers standard prevention messaging

MENTAL HEALTH LOGIC:
- mh_red_flag_present OR high mh_risk_score triggers emergency mental health care  
- moderate triggers urgent PHC review  
- mild persistent triggers routine PHC screening  
- mild transient triggers psychoeducation and self-care

These are aligned with the principles of:
- NDoH HIV Testing Services  
- NDoH PrEP/PEP guidance  
- NDoH Mental Health Policy Framework (stepped care)

The system never outputs diagnoses or drug regimens.

---------------------------------------------------------------------

## 8. Batch Processing of Conversations

Conversations are processed in batches of N for:
- predictable throughput
- clean progress logging
- reduced overhead
- no concurrency complexity

Batch number, N, is instantiated in .env.

---------------------------------------------------------------------



## 9. Environment Variables

INPUT_PATH  
OUTPUT_JSONL_PATH  
OUTPUT_CSV_PATH  
DEEPSEEK_API_KEY  
DEEPSEEK_API_URL  
DEEPSEEK_MODEL  
MODE  
MAX_CONVERSATIONS  
BATCH_SIZE  
LLM_TIMEOUT_SECONDS  
RANDOM_SEED  

Everything is externalised.

---------------------------------------------------------------------

## 10. Purpose of run.sh 

run.sh loads .env and runs the script.

Why this matters:
- makes execution identical across machines
- ensures reproducibility in containers and CI
- keeps Python code free of environment bootstrapping concerns

---------------------------------------------------------------------

## 11. How Requirements Are Satisfied

Requirement: Produce risk scores for HIV and mental health.  
- Implemented via hiv_risk_score and mh_risk_score using deterministic mapping from LLM-classified levels.

Requirement: Provide recommendations aligned with NDoH guidelines.  
- Implemented via rule-based HIV and MH recommendation functions tied to NDoH prevention, HTS, PrEP/PEP, and mental health stepped-care principles.

Requirement: Grounded output, reduced hallucinations.  
- LLM limited to extraction only; all decisions deterministic.

Requirement: Single lean Python script.  
- Entire pipeline contained in main.py.

Requirement: Safe, auditable, reproducible.  
- All formulas explicit; all thresholds hard-coded; no embeddings; environment-configured.

---------------------------------------------------------------------

## 12. Final Notes

- This project demonstrates deterministic scoring, safe use of LLMs, and alignment with national health frameworks while fully adhering to the Build Directive. The end-to-end logic is transparent and reproducible, and the system avoids all domains of hallucination-prone generation.

- The input data that was provided seemed to haver been effectively the same conversation pasted 100 times. This is reflected by the scores shown in the output files in the **"outputs_provided_data"** directory for all 100 conversations being exactly the same. Due to this I generated synthetic data that would produce results that allow for testing performance of the scoring and recommendation procedure. The resuls for these input data are shown in the **"outputs_generated_data"** directory.

- I have intentionally made this README as comprehensive as possible to detail my reasoning.

