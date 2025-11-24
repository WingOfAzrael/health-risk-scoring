#!/usr/bin/env python3
"""
main.py

Single-file, deterministic scoring + triage pipeline for WhatsApp health conversations.

Conversations are analysed for:

1. General clinical triage risk (0–1)
2. HIV acquisition risk (0–1)
3. Mental health disorder risk (0–1)

The script produces three outputs per conversation:
- Structured LLM classification (LLM = parser only)
- Deterministic 0–1 risk scores
- High-level recommendations aligned with South African NDoH (HIV prevention/testing + MH stepped care)

Configuration via environment variables:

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

This tool is for analytical/assessment purposes only and is NOT a medical device.
"""

import csv
import json
import logging
import os
import random
import re
import sys
from dataclasses import dataclass, asdict
from functools import lru_cache
from typing import Any, Dict, List, Optional

import requests

# --------------------------------------------------
# Determinism / Global Setup
# --------------------------------------------------

DEFAULT_RANDOM_SEED = int(os.environ.get("RANDOM_SEED", "42"))
random.seed(DEFAULT_RANDOM_SEED)

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s",
    stream=sys.stdout,
)

# --------------------------------------------------
# Data Classes
# --------------------------------------------------

@dataclass
class Conversation:
    conversation_id: str
    raw_text: str
    start_timestamp: Optional[str]
    num_lines: int


@dataclass
class ParsedLLMResult:
    # general triage fields
    urgency_level: int
    severity_level: int
    red_flag_present: bool
    duration_category: int
    issue_type: str
    primary_complaint: str
    high_level_summary: str

    # HIV fields
    hiv_risk_level: int
    hiv_risk_factors: str
    recent_high_risk_exposure: bool

    # Mental health fields
    mh_risk_level: int
    mh_red_flag_present: bool
    mh_primary_concern: str


@dataclass
class Scores:
    urgency_score: float
    severity_score: float
    chronicity_score: float
    red_flag_score: float
    risk_score: float
    self_care_score: float

    hiv_risk_score: float
    mh_risk_score: float


@dataclass
class Triage:
    care_level: str
    label: str
    explanation: str


@dataclass
class Recommendations:
    hiv_recommendation_level: str
    hiv_recommendation_text: str
    mh_recommendation_level: str
    mh_recommendation_text: str


@dataclass
class ConversationAnalysis:
    conversation_id: str
    meta: Dict[str, Any]
    parsed: ParsedLLMResult
    scores: Scores
    triage: Triage
    recommendations: Recommendations

# --------------------------------------------------
# Constants
# --------------------------------------------------

CONVERSATION_DELIMITER = "========== Conversation =========="

CARE_LEVEL_TEMPLATES = {
    "emergency": {
        "label": "Emergency care recommended",
        "explanation": (
            "Based on the severity, urgency, and presence of warning signs, this case should "
            "receive immediate in-person assessment at an emergency or urgent care facility."
        ),
    },
    "urgent_clinic": {
        "label": "Same-day clinic or urgent care",
        "explanation": (
            "Symptoms require same-day in-person review by a clinician, especially if they "
            "progress or worsen."
        ),
    },
    "routine_gp": {
        "label": "Routine in-person review",
        "explanation": (
            "A clinical review within a few days is recommended if symptoms persist or worsen."
        ),
    },
    "self_care_possible": {
        "label": "Self-care may be appropriate",
        "explanation": (
            "Symptoms appear mild and stable. Self-care may be reasonable, with advice to seek "
            "clinical care if symptoms evolve."
        ),
    },
}

# --------------------------------------------------
# Env Helpers
# --------------------------------------------------

def env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw.strip())
    except ValueError:
        logging.warning("Invalid integer for %s=%r; using default=%d", name, raw, default)
        return default

def env_str(name: str, default: str) -> str:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip()

# --------------------------------------------------
# Conversation Parsing
# --------------------------------------------------

@lru_cache(maxsize=1)
def timestamp_regex() -> re.Pattern:
    return re.compile(r"^\[(?P<ts>[^\]]+)\]")

def parse_conversations(raw_text: str, max_conversations: Optional[int] = None) -> List[Conversation]:
    chunks = [c.strip() for c in raw_text.split(CONVERSATION_DELIMITER) if c.strip()]
    if max_conversations:
        chunks = chunks[:max_conversations]

    conversations = []
    for idx, chunk in enumerate(chunks, start=1):
        lines = chunk.splitlines()
        ts_match = timestamp_regex().match(lines[0].strip()) if lines else None
        ts = ts_match.group("ts") if ts_match else None
        conversations.append(
            Conversation(
                conversation_id=f"conv_{idx:04d}",
                raw_text=chunk,
                start_timestamp=ts,
                num_lines=len(lines),
            )
        )

    logging.info("Parsed %d conversations", len(conversations))
    return conversations

# --------------------------------------------------
# LLM Client
# --------------------------------------------------

class LLMClient:
    def __init__(self, api_key: str, api_url: str, model: str, timeout_seconds: int):
        self.api_key = api_key
        self.api_url = api_url
        self.model = model
        self.timeout_seconds = timeout_seconds

    def classify_conversation(self, conv: Conversation) -> ParsedLLMResult:

        system_prompt = (
            "You are a medical triage classifier. Output ONLY a JSON object. "
            "NO markdown. NO explanations.\n\n"
            "JSON fields required:\n"
            "- urgency_level: int 0–3\n"
            "- severity_level: int 0–3\n"
            "- red_flag_present: bool\n"
            "- duration_category: int 0–2\n"
            "- issue_type: string\n"
            "- primary_complaint: string\n"
            "- high_level_summary: string\n"
            "- hiv_risk_level: int 0–3\n"
            "- hiv_risk_factors: string\n"
            "- recent_high_risk_exposure: bool\n"
            "- mh_risk_level: int 0–3\n"
            "- mh_red_flag_present: bool\n"
            "- mh_primary_concern: string\n"
            "\nRules:\n"
            "- Classify only. No diagnosis. No medication suggestions.\n"
            "- If uncertain, choose the safest conservative value.\n"
        )

        user_prompt = (
            f"Conversation text:\n\n{conv.raw_text}\n\n"
            "Now output the JSON classification object."
        )

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,
            "top_p": 0.1,
        }

        response = requests.post(
            self.api_url,
            json=payload,
            headers=headers,
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]

        # Optional: log a small snippet for debugging
        logging.debug("Raw LLM content for %s: %r", conv.conversation_id, content[:300])

        try:
            obj = safe_json_from_content(content, conv.conversation_id)
        except json.JSONDecodeError as e:
            logging.error("JSON parse error for %s: %s", conv.conversation_id, e)
            raise

        return coerce_parsed_result(obj, conv_id=conv.conversation_id)

# --------------------------------------------------
# Safe JSON Extraction
# --------------------------------------------------

def safe_json_from_content(content: str, conv_id: str) -> Dict[str, Any]:
    content_stripped = content.strip()

    # Fast path: if it looks like plain JSON starting with '{'
    if content_stripped.startswith("{") and content_stripped.endswith("}"):
        return json.loads(content_stripped)

    # Handle markdown fences like ```json ... ```
    if content_stripped.startswith("```"):
        # strip leading and trailing fences
        # very conservative: take everything between first '{' and last '}'
        start = content_stripped.find("{")
        end = content_stripped.rfind("}")
        if start != -1 and end != -1 and end > start:
            inner = content_stripped[start:end+1]
            return json.loads(inner)

    # General fallback: look for first '{' and last '}' anywhere
    start = content_stripped.find("{")
    end = content_stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        inner = content_stripped[start:end+1]
        return json.loads(inner)

    # If we reach here, we have nothing that looks like JSON
    logging.error("No JSON object found in LLM content for %s: %r", conv_id, content_stripped[:300])
    # Let this raise a JSONDecodeError with a clear message
    raise json.JSONDecodeError("No JSON object found in LLM output", content_stripped, 0)

# --------------------------------------------------
# Coercion
# --------------------------------------------------

def coerce_parsed_result(obj: Dict[str, Any], conv_id: str) -> ParsedLLMResult:

    def get_int(name, default, lo, hi):
        v = obj.get(name, default)
        try:
            v = int(v)
        except:
            return default
        return max(lo, min(hi, v))

    def get_bool(name, default):
        v = obj.get(name, default)
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.lower() in ("true", "1", "yes")
        if isinstance(v, (int, float)):
            return bool(v)
        return default

    def get_str(name, default):
        v = obj.get(name, default)
        return str(v).strip() if v else default

    return ParsedLLMResult(
        urgency_level=get_int("urgency_level",1,0,3),
        severity_level=get_int("severity_level",1,0,3),
        red_flag_present=get_bool("red_flag_present",False),
        duration_category=get_int("duration_category",1,0,2),
        issue_type=get_str("issue_type","unspecified"),
        primary_complaint=get_str("primary_complaint","Not specified."),
        high_level_summary=get_str("high_level_summary","Summary unavailable."),

        hiv_risk_level=get_int("hiv_risk_level",0,0,3),
        hiv_risk_factors=get_str("hiv_risk_factors","Not specified."),
        recent_high_risk_exposure=get_bool("recent_high_risk_exposure",False),

        mh_risk_level=get_int("mh_risk_level",0,0,3),
        mh_red_flag_present=get_bool("mh_red_flag_present",False),
        mh_primary_concern=get_str("mh_primary_concern","Not specified."),
    )


# --------------------------------------------------
# Scoring
# --------------------------------------------------

def compute_scores(parsed: ParsedLLMResult) -> Scores:

    urgency_score = parsed.urgency_level / 3
    severity_score = parsed.severity_level / 3
    chronicity_score = parsed.duration_category / 2
    red_flag_score = 1.0 if parsed.red_flag_present else 0.0

    # HIV + MH risk (0–1)
    hiv_risk_score = parsed.hiv_risk_level / 3
    mh_risk_score = parsed.mh_risk_level / 3

    # general triage risk
    risk_base = (
        0.5 * urgency_score +
        0.3 * severity_score +
        0.2 * red_flag_score
    )
    risk_score = risk_base + 0.1 * chronicity_score
    risk_score = max(0, min(1, risk_score))
    self_care_score = 1 - risk_score

    return Scores(
        urgency_score=urgency_score,
        severity_score=severity_score,
        chronicity_score=chronicity_score,
        red_flag_score=red_flag_score,
        risk_score=risk_score,
        self_care_score=self_care_score,
        hiv_risk_score=hiv_risk_score,
        mh_risk_score=mh_risk_score,
    )

# --------------------------------------------------
# Triage
# --------------------------------------------------

def determine_triage(scores: Scores, parsed: ParsedLLMResult) -> Triage:
    risk = scores.risk_score
    red = parsed.red_flag_present

    if red or risk >= 0.75:
        key = "emergency"
    elif risk >= 0.5:
        key = "urgent_clinic"
    elif risk >= 0.25:
        key = "routine_gp"
    else:
        key = "self_care_possible"

    return Triage(
        care_level=key,
        label=CARE_LEVEL_TEMPLATES[key]["label"],
        explanation=CARE_LEVEL_TEMPLATES[key]["explanation"],
    )

# --------------------------------------------------
# Recommendations (HIV & Mental Health)
# --------------------------------------------------

def build_hiv_recommendation(scores: Scores, parsed: ParsedLLMResult):
    r = scores.hiv_risk_score
    recent = parsed.recent_high_risk_exposure

    if recent:
        return (
            "urgent_pep_assessment",
            (
                "Recent possible HIV exposure suggested. In line with South African NDoH HIV prevention "
                "guidance, an urgent in-person assessment for HIV testing and consideration of PEP is "
                "recommended if within the appropriate time window."
            )
        )

    if r >= 0.67:
        return (
            "high_risk_prep_discussion",
            (
                "Ongoing high-risk behaviours indicated. As per NDoH HIV Testing Services and PrEP guidelines, "
                "offer HIV testing now, regular repeat testing, and assess eligibility for PrEP."
            )
        )

    if r >= 0.33:
        return (
            "moderate_risk_routine_hts",
            (
                "Some HIV risk factors present. Routine HIV testing and prevention counselling, consistent "
                "with NDoH HIV Testing Services policy, is recommended."
            )
        )

    return (
        "low_risk_standard_prevention",
        (
            "Low current HIV risk. Standard prevention messaging and routine HIV testing remain appropriate."
        )
    )


def build_mh_recommendation(scores: Scores, parsed: ParsedLLMResult):
    r = scores.mh_risk_score
    red = parsed.mh_red_flag_present

    if red or r >= 0.75:
        return (
            "emergency_mental_health_care",
            (
                "Severe symptoms or mental health red flags detected. In line with the NDoH Mental Health "
                "Policy Framework's stepped-care model, urgent in-person crisis or emergency assessment "
                "is recommended."
            )
        )

    if r >= 0.5:
        return (
            "urgent_phc_mental_health_review",
            (
                "Moderate mental health symptoms affecting functioning. Primary care mental health "
                "assessment is recommended in accordance with NDoH PHC integration guidelines."
            )
        )

    if r >= 0.25:
        return (
            "routine_phc_screening_and_support",
            (
                "Mild but persistent symptoms. A routine mental health screening and brief intervention at "
                "primary care level is appropriate under the NDoH stepped-care framework."
            )
        )

    return (
        "psychoeducation_and_self_care",
        (
            "Symptoms currently mild or transient. Psychoeducation and self-care strategies with clear "
            "instructions to seek help if symptoms worsen align with NDoH stepped-care principles."
        )
    )

# --------------------------------------------------
# Analysis
# --------------------------------------------------

def analyze_conversation(conv: Conversation, client: LLMClient) -> ConversationAnalysis:
    try:
        parsed = client.classify_conversation(conv)
    except Exception as e:
        logging.error("LLM failure for %s: %s", conv.conversation_id, e)
        parsed = ParsedLLMResult(
            urgency_level=2,
            severity_level=2,
            red_flag_present=False,
            duration_category=1,
            issue_type="fallback",
            primary_complaint="LLM failure",
            high_level_summary="LLM error fallback.",
            hiv_risk_level=1,
            hiv_risk_factors="Unknown",
            recent_high_risk_exposure=False,
            mh_risk_level=1,
            mh_red_flag_present=False,
            mh_primary_concern="Unknown",
        )

    scores = compute_scores(parsed)
    triage = determine_triage(scores, parsed)

    hiv_level, hiv_text = build_hiv_recommendation(scores, parsed)
    mh_level, mh_text = build_mh_recommendation(scores, parsed)

    rec = Recommendations(
        hiv_recommendation_level=hiv_level,
        hiv_recommendation_text=hiv_text,
        mh_recommendation_level=mh_level,
        mh_recommendation_text=mh_text,
    )

    meta = {
        "start_timestamp": conv.start_timestamp,
        "num_lines": conv.num_lines,
    }

    return ConversationAnalysis(
        conversation_id=conv.conversation_id,
        meta=meta,
        parsed=parsed,
        scores=scores,
        triage=triage,
        recommendations=rec,
    )

# --------------------------------------------------
# Output Writers
# --------------------------------------------------

def write_jsonl(analyses: List[ConversationAnalysis], path: str):
    with open(path, "w", encoding="utf-8") as f:
        for a in analyses:
            row = {
                "conversation_id": a.conversation_id,
                "meta": a.meta,
                "parsed": asdict(a.parsed),
                "scores": asdict(a.scores),
                "triage": asdict(a.triage),
                "recommendations": asdict(a.recommendations),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv_summary(analyses: List[ConversationAnalysis], path: str):
    fieldnames = [
        "conversation_id",
        "start_timestamp",
        "issue_type",
        "urgency_score",
        "severity_score",
        "chronicity_score",
        "red_flag_score",
        "risk_score",
        "self_care_score",
        "hiv_risk_score",
        "mh_risk_score",
        "care_level",
        "hiv_recommendation_level",
        "mh_recommendation_level",
    ]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for a in analyses:
            writer.writerow({
                "conversation_id": a.conversation_id,
                "start_timestamp": a.meta.get("start_timestamp"),
                "issue_type": a.parsed.issue_type,
                "urgency_score": f"{a.scores.urgency_score:.4f}",
                "severity_score": f"{a.scores.severity_score:.4f}",
                "chronicity_score": f"{a.scores.chronicity_score:.4f}",
                "red_flag_score": f"{a.scores.red_flag_score:.4f}",
                "risk_score": f"{a.scores.risk_score:.4f}",
                "self_care_score": f"{a.scores.self_care_score:.4f}",
                "hiv_risk_score": f"{a.scores.hiv_risk_score:.4f}",
                "mh_risk_score": f"{a.scores.mh_risk_score:.4f}",
                "care_level": a.triage.care_level,
                "hiv_recommendation_level": a.recommendations.hiv_recommendation_level,
                "mh_recommendation_level": a.recommendations.mh_recommendation_level,
            })

# --------------------------------------------------
# Self-Tests
# --------------------------------------------------

def run_self_tests() -> int:
    logging.info("Running basic self-tests...")

    parsed = ParsedLLMResult(
        urgency_level=3, severity_level=3, red_flag_present=True,
        duration_category=2, issue_type="t", primary_complaint="c",
        high_level_summary="h",

        hiv_risk_level=2, hiv_risk_factors="",
        recent_high_risk_exposure=False,

        mh_risk_level=1, mh_red_flag_present=False,
        mh_primary_concern=""
    )
    scores = compute_scores(parsed)
    assert 0 <= scores.risk_score <= 1
    assert 0 <= scores.hiv_risk_score <= 1
    assert 0 <= scores.mh_risk_score <= 1

    logging.info("Self-tests passed.")
    return 0

# --------------------------------------------------
# Main
# --------------------------------------------------

def main() -> int:

    mode = env_str("MODE", "run")
    if mode == "test":
        return run_self_tests()

    input_path = env_str("INPUT_PATH", "health_ai_whatsapp_100_conversations_long.txt")
    output_jsonl_path = env_str("OUTPUT_JSONL_PATH", "diagnostic_analysis.jsonl")
    output_csv_path = env_str("OUTPUT_CSV_PATH", "diagnostic_summary.csv")
    batch_size = env_int("BATCH_SIZE", 20)

    if not os.path.exists(input_path):
        logging.error("Input file missing: %s", input_path)
        return 1

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        logging.error("Missing DEEPSEEK_API_KEY")
        return 1

    client = LLMClient(
        api_key=api_key,
        api_url=env_str("DEEPSEEK_API_URL", "https://api.deepseek.com/v1/chat/completions"),
        model=env_str("DEEPSEEK_MODEL", "deepseek-chat"),
        timeout_seconds=env_int("LLM_TIMEOUT_SECONDS", 30),
    )

    with open(input_path, "r", encoding="utf-8") as f:
        raw = f.read()

    conversations = parse_conversations(raw, max_conversations=os.environ.get("MAX_CONVERSATIONS"))
    if not conversations:
        logging.error("No conversations found")
        return 1

    analyses: List[ConversationAnalysis] = []

    total = len(conversations)
    logging.info("Processing %d conversations in batches of %d", total, batch_size)

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch = conversations[start:end]
        logging.info("Batch %d-%d", start+1, end)

        for conv in batch:
            try:
                analysis = analyze_conversation(conv, client)
                analyses.append(analysis)
            except Exception as e:
                logging.error("Failed on %s: %s", conv.conversation_id, e)

    write_jsonl(analyses, output_jsonl_path)
    write_csv_summary(analyses, output_csv_path)

    logging.info("Done. Wrote %d analyses.", len(analyses))
    logging.info("JSONL: %s", output_jsonl_path)
    logging.info("CSV:   %s", output_csv_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
