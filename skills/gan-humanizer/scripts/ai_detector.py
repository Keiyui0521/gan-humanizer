#!/usr/bin/env python3
"""
Local Apple Silicon (MLX) AI-predictability detector for gan-humanizer.

Computes real token-level next-token predictability using a matched Base + Instruct
MLX 4-bit model pair (default: Qwen2.5-1.5B-4bit + Qwen2.5-1.5B-Instruct-4bit):
  - Binoculars score: log_ppl(instruct) / cross_entropy(base, instruct)
    (Hans et al., 2024; lower = more AI-like, higher = more human-like)
  - Instruct Perplexity (PPL) and Base Perplexity
  - GLTR token rank bands under Instruct model:
    top10_pct (green), rank11_100_pct (yellow), rank101_1000_pct (red),
    rank1000plus_pct (purple, used as anti-gibberish ceiling)
  - Sentence-level burstiness: std-dev of per-sentence NLL and per-sentence PPL
  - Hot spans: most predictable sentences + longest consecutive Top-10 token runs
  - Analytical Fast-DetectGPT conditional curvature (fast_detect_z & self_curvature_z)
  - Domain-general AI-revised stylometric risk (Axis 2) + lexical/discourse tells
  - Turnitin-style sliding windows (default 5 sentences, stride 2)
  - Explicit verdicts: PASS, REJECT_AI, REJECT_GIBBERISH

Subcommands:
  score   --file <path_or_dash> [--sample <path>] [--calibration-file <path.json>]
          [--preset fast|strong] [--model <id>] [--observer-model <id>] [--single-model]
          [--window-sentences 5] [--window-stride 2] [--cross-check]
          [--classifier-model <id>] [--classifier-threshold <float>] [--json]
  compare --orig <path> --candidates <p1> <p2> ... [--sample <path>] [--calibration-file <path.json>]
          [--preset fast|strong] [--model <id>] [--observer-model <id>] [--single-model]
          [--cross-check] [--classifier-model <id>] [--classifier-threshold <float>] [--json]
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import io
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Keep stdout clean for --json output
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import numpy as np

DEFAULT_PERFORMER_MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
DEFAULT_OBSERVER_MODEL = "mlx-community/Qwen2.5-1.5B-4bit"
DEFAULT_CLASSIFIER_MODEL = "fakespot-ai/roberta-base-ai-text-detection-v1"
DEFAULT_CLASSIFIER_THRESHOLD = 0.50
DEFAULT_MAX_PREFIX_TOKENS = 512
PANGRAM_TASK_ENDPOINT = "https://text.external-api.pangram.com/task"
DEFAULT_PANGRAM_ENV_PATH = Path.home() / ".config" / "gan-humanizer" / ".env"
DEFAULT_PANGRAM_CACHE_DIR = Path.home() / ".cache" / "gan-humanizer" / "pangram_cache"
DEFAULT_PANGRAM_LOG_PATH = Path.home() / ".cache" / "gan-humanizer" / "pangram_audit.jsonl"
DEFAULT_PANGRAM_BUDGET = 5
PANGRAM_RESPONSE_KEYS = (
    "headline",
    "prediction",
    "fraction_ai",
    "fraction_ai_assisted",
    "fraction_human",
    "windows",
    "version",
)


class PangramBudgetExceededError(RuntimeError):
    """Raised when the configured live Pangram API call budget is exhausted."""

MODEL_PRESETS: Dict[str, Tuple[str, str]] = {
    "fast": (DEFAULT_PERFORMER_MODEL, DEFAULT_OBSERVER_MODEL),
    "strong": (
        "mlx-community/Qwen2.5-3B-Instruct-4bit",
        "mlx-community/Qwen2.5-3B-4bit",
    ),
}

# Empirically calibrated defaults for Qwen2.5-1.5B Base + Instruct (4-bit)
# calibrated on a 50% train split (N=28) of an N=56 multi-cohort corpus
# (pre-2022 published papers, pre-2022 ESL student essays, 6 AI model families,
# and gibberish traps) and validated on the held-out 50% test split (N=28).
DEFAULT_THRESHOLDS = {
    "min_binoculars": 0.82,            # Below this => REJECT_AI (same-family / greedy AI)
    "min_ppl_hard": 10.0,              # Below this => REJECT_AI (smooth AI predictability)
    "min_ppl_compound": 10.5,          # Combined with high top10 or flat sentence_ppl_std => REJECT_AI
    "max_top10_compound": 82.0,        # Above this when ppl < min_ppl_compound => REJECT_AI
    "hard_max_top10_pct": 86.0,        # Above this alone => REJECT_AI
    "min_sentence_ppl_std": 3.5,       # Flat sentence-level PPL burstiness when ppl < min_ppl_compound
    "max_rank1000plus_pct": 9.0,       # Above this => REJECT_GIBBERISH (blocks thesaurus salad / broken English)
    "max_ppl_gibberish": 150.0,        # Above this => REJECT_GIBBERISH
    "sweet_spot_ppl_max": 28.0,        # Informational upper bound for natural academic prose (prevents over-cooking)
    "max_ai_revised_risk": 62.0,       # Axis 2 gate: catches over-compressed / AI-revised prose (0..100)
    "min_words_for_verdict": 15,       # Shorter snippets/headings get SKIP instead of false REJECT
}

# Domain-general academic priors for Axis 2 (AI-revised stylometric risk)
DEFAULT_AI_REVISED_PRIORS: Dict[str, float] = {
    "f_ref": 0.40,
    "a_ref": 0.055,
    "w_ref": 5.25,
    "c_ref": 0.14,
    "p_ref": 0.18,
    "hyph_ref": 0.10,
    "s4_ref": 0.48,
    "nom_ref": 0.045,
    "fp_ref": 0.015,
    "comma_ref": 1.25,
}

CALIBRATION_PROFILES: Dict[str, Dict[str, Dict[str, float]]] = {
    "default": {
        "thresholds": {},
        "priors": {},
    },
    "pangram": {
        "thresholds": {
            "max_ai_revised_risk": 44.0,
            "sweet_spot_ppl_max": 25.0,
        },
        "priors": {
            "f_ref": 0.42,
            "a_ref": 0.055,
            "w_ref": 5.15,
            "c_ref": 0.13,
            "p_ref": 0.14,
            "hyph_ref": 0.08,
            "s4_ref": 0.50,
            "nom_ref": 0.040,
            "fp_ref": 0.020,
            "comma_ref": 1.35,
        },
    },
}


def resolve_calibration_profile(profile: str = "default") -> Tuple[Dict[str, float], Dict[str, float]]:
    """Return baseline (thresholds, priors) for a named calibration profile."""
    if profile not in CALIBRATION_PROFILES:
        raise ValueError(f"Unknown calibration profile: {profile}")
    thresholds = dict(DEFAULT_THRESHOLDS)
    thresholds.update(CALIBRATION_PROFILES[profile]["thresholds"])
    priors = dict(DEFAULT_AI_REVISED_PRIORS)
    priors.update(CALIBRATION_PROFILES[profile]["priors"])
    return thresholds, priors

# Academic abbreviations that should not trigger sentence splits
_ABBREV_RE = re.compile(
    r"(?:"
    r"\b(?:e\.g|i\.e|cf|vs|etc|al|Fig|Figs|No|Nos|Dr|Prof|Mr|Mrs|Ms|St|Jr|Sr|"
    r"Ch|Sec|Vol|pp|p|n|ed|eds|trans|rev|repr|approx|ca|viz|ibid|op|cit)"
    r"|\b[A-Z]"
    r")\.$"
)

_HEADING_RE = re.compile(r"^\s{0,3}(?:#{1,6}\s+|[-*_]{3,}\s*$|```)")
_REFERENCES_HEADING_RE = re.compile(
    r"^\s{0,3}#{1,6}\s+(?:references|reference|bibliography|works\s+cited)\s*$",
    re.IGNORECASE,
)


@dataclass
class SpanRecord:
    index: int
    start_char: int
    end_char: int
    text: str
    is_prose: bool = True


def split_paragraphs(text: str) -> List[SpanRecord]:
    """Split text into paragraphs on blank lines, preserving exact char offsets.

    Entries following a top-level References / Bibliography / Works Cited heading
    are marked `is_prose=False` so bibliographic citations are never scored as prose.
    """
    paragraphs: List[SpanRecord] = []
    # Match maximal blocks separated by blank lines
    idx = 0
    in_references = False
    for match in re.finditer(r"(?:^|\n\s*\n)([^\n].*?)(?=\n\s*\n|\Z)", text, flags=re.DOTALL):
        raw = match.group(1)
        start = match.start(1)
        end = match.end(1)
        stripped = raw.strip()
        if not stripped:
            continue
        lead_ws = len(raw) - len(raw.lstrip())
        trail_ws = len(raw) - len(raw.rstrip())
        s_pos = start + lead_ws
        e_pos = end - trail_ws
        # Check if pure markdown heading / divider / fence
        lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        is_heading_only = len(lines) == 1 and bool(_HEADING_RE.match(lines[0]))
        if is_heading_only and _REFERENCES_HEADING_RE.match(lines[0]):
            in_references = True
        elif is_heading_only and in_references:
            # A subsequent markdown heading (e.g., Appendix) exits the references block
            in_references = False
        idx += 1
        paragraphs.append(
            SpanRecord(
                index=idx,
                start_char=s_pos,
                end_char=e_pos,
                text=stripped,
                is_prose=(not is_heading_only) and (not in_references),
            )
        )
    if not paragraphs and text.strip():
        stripped = text.strip()
        s_pos = text.find(stripped)
        paragraphs.append(
            SpanRecord(
                index=1,
                start_char=s_pos,
                end_char=s_pos + len(stripped),
                text=stripped,
                is_prose=not bool(_HEADING_RE.match(stripped)),
            )
        )
    return paragraphs


def split_sentences(text: str, base_offset: int = 0) -> List[SpanRecord]:
    """Split text into academic-, quote-, and citation-aware sentences with exact character offsets.

    Tracks double-quote state strictly within the input string and resets cleanly across
    paragraph breaks so an unmatched quote in one paragraph never collapses subsequent paragraphs.
    """
    sentences: List[SpanRecord] = []
    n = len(text)
    sent_start = 0
    i = 0
    in_curly_dq = False
    in_straight_dq = False

    def emit(start_i: int, end_i: int) -> None:
        chunk = text[start_i:end_i]
        stripped = chunk.strip()
        if not stripped:
            return
        lead = len(chunk) - len(chunk.lstrip())
        trail = len(chunk) - len(chunk.rstrip())
        sentences.append(
            SpanRecord(
                index=len(sentences) + 1,
                start_char=base_offset + start_i + lead,
                end_char=base_offset + end_i - trail,
                text=stripped,
                is_prose=True,
            )
        )

    def _has_closing_quote_in_para(pos: int, want_curly: bool, want_straight: bool) -> bool:
        para_end_m = re.search(r"\n\s*\n", text[pos:])
        limit = pos + para_end_m.start() if para_end_m else n
        sub = text[pos:limit]
        if want_curly and "”" in sub:
            return True
        if want_straight and '"' in sub:
            return True
        return False

    while i < n:
        ch = text[i]

        # Reset quote state at paragraph breaks so unmatched quotes stay strictly paragraph-scoped
        if ch == "\n":
            m_pb = re.match(r"\n\s*\n", text[i:])
            if m_pb:
                in_curly_dq = False
                in_straight_dq = False
                i += m_pb.end()
                continue

        if ch == "“":
            in_curly_dq = True
            i += 1
            continue
        if ch == "”":
            in_curly_dq = False
            i += 1
            continue
        if ch == '"':
            in_straight_dq = not in_straight_dq
            i += 1
            continue

        if ch in ".!?":
            was_in_quote = in_curly_dq or in_straight_dq
            tmp_curly = in_curly_dq
            tmp_straight = in_straight_dq

            # Consume trailing closing quotes/parens/brackets/ellipsis while updating quote state
            j = i + 1
            while j < n and text[j] in ".!?\"')]}”’":
                if text[j] == "”":
                    tmp_curly = False
                elif text[j] == '"':
                    tmp_straight = not tmp_straight
                j += 1

            # Must be followed by whitespace or end of string to be a boundary
            if j == n or text[j].isspace():
                candidate = text[sent_start : i + 1].strip()
                is_decimal = ch == "." and i > 0 and i + 1 < n and text[i - 1].isdigit() and text[i + 1].isdigit()
                is_abbrev = ch == "." and bool(_ABBREV_RE.search(candidate))

                k = j
                while k < n and text[k].isspace():
                    k += 1

                closed_quote_here = was_in_quote and not (tmp_curly or tmp_straight)
                still_in_quote = tmp_curly or tmp_straight

                next_is_paren = k < n and text[k] in "(["
                next_is_lower = k < n and text[k].islower()
                paren_citation_follows = False
                if next_is_paren:
                    m_par = re.match(r"^(?:\([^)\n]{1,120}\)|\[[^\]\n]{1,60}\])\s*(?:[.!?]|$)", text[k:])
                    if m_par or re.match(
                        r"^\([^)\n]*(?:(?:19|20)\d{2}[a-z]?|§\s*\d|pp?\.\s*\d+|\bnote\s+\d+|\bcf\.|\b(?:ibid|ebid)\.)",
                        text[k:],
                        re.IGNORECASE,
                    ):
                        paren_citation_follows = True

                inside_matched_bang_q = (
                    ch in "!?"
                    and still_in_quote
                    and _has_closing_quote_in_para(j, tmp_curly, tmp_straight)
                )

                suppress_quote_split = (
                    (closed_quote_here and (next_is_paren or next_is_lower))
                    or (ch in "!?" and paren_citation_follows)
                    or inside_matched_bang_q
                )

                if not is_decimal and not is_abbrev and not suppress_quote_split:
                    in_curly_dq = tmp_curly
                    in_straight_dq = tmp_straight
                    emit(sent_start, j)
                    sent_start = k
                    i = k
                    continue

            in_curly_dq = tmp_curly
            in_straight_dq = tmp_straight
            i = j
            continue

        i += 1

    if sent_start < n:
        emit(sent_start, n)

    return sentences


def count_words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", text))


# Lightweight deterministic lexical-tell & left-context echo diagnostics
# (informational / polish triggers ONLY — never a hard gibberish veto).
_AI_CLICHE_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("cliche:delve", re.compile(r"\bdelv(?:e|es|ed|ing)\b", re.IGNORECASE)),
    ("cliche:pivotal", re.compile(r"\bpivotal\b", re.IGNORECASE)),
    ("cliche:underscore", re.compile(r"\bunderscor(?:e|es|ed|ing)\b", re.IGNORECASE)),
    ("cliche:tapestry", re.compile(r"\btapestr(?:y|ies)\b", re.IGNORECASE)),
    ("cliche:multifaceted", re.compile(r"\bmultifaceted\b", re.IGNORECASE)),
    ("cliche:nuanced", re.compile(r"\bnuanced\b", re.IGNORECASE)),
    ("cliche:manifesting", re.compile(r"\bmanifesting\b", re.IGNORECASE)),
    ("cliche:testament", re.compile(r"\btestament\b", re.IGNORECASE)),
    ("cliche:paramount", re.compile(r"\bparamount\b", re.IGNORECASE)),
    ("cliche:foster", re.compile(r"\bfoster(?:s|ed|ing)\b", re.IGNORECASE)),
    ("cliche:bolster", re.compile(r"\bbolster(?:s|ed|ing)\b", re.IGNORECASE)),
    ("cliche:garner", re.compile(r"\bgarner(?:s|ed|ing)\b", re.IGNORECASE)),
    ("cliche:revolutionize", re.compile(r"\brevolutioniz(?:e|es|ed|ing)\b", re.IGNORECASE)),
    ("cliche:embark", re.compile(r"\bembark(?:s|ed|ing)\b", re.IGNORECASE)),
    ("cliche:beacon", re.compile(r"\bbeacon\b", re.IGNORECASE)),
    ("cliche:myriad", re.compile(r"\bmyriad\b", re.IGNORECASE)),
    ("cliche:spearhead", re.compile(r"\bspearhead(?:s|ed|ing)\b", re.IGNORECASE)),
    ("cliche:ever-evolving", re.compile(r"\bever-evolving\b", re.IGNORECASE)),
    ("cliche:realm", re.compile(r"\bin\s+the\s+realm\s+of\b", re.IGNORECASE)),
    ("cliche:crucial_role", re.compile(r"\bplay(?:s|ed|ing)?\s+a\s+(?:crucial|pivotal|vital|key)\s+role\b", re.IGNORECASE)),
    ("cliche:worth_noting", re.compile(r"\bit\s+is\s+(?:worth|important\s+to)\s+not(?:ing|e)\b", re.IGNORECASE)),
    ("cliche:pave_the_way", re.compile(r"\bpav(?:e|es|ed|ing)\s+the\s+way\b", re.IGNORECASE)),
    ("cliche:shed_light", re.compile(r"\bshed(?:s|ding)?\s+light\s+on\b", re.IGNORECASE)),
]

_SUMMARY_OPENER_RE = re.compile(
    r"^(In\s+summary|In\s+conclusion|To\s+summarize|To\s+conclude|In\s+essence),",
    re.IGNORECASE,
)

_FORMAL_TRANSITION_OPEN_RE = re.compile(
    r"^(Moreover|Furthermore|Nevertheless|Consequently|Additionally),",
    re.IGNORECASE,
)

_PARTICIPLE_PADDING_RE = re.compile(
    r"(?:,|—|--)\s+"
    r"(highlighting|emphasizing|underscoring|demonstrating|showcasing|reflecting|"
    r"illustrating|ensuring|fostering|enabling|allowing|providing\s+insights|"
    r"reinforcing|prompting|alerting|paving|bridging|symbolizing|"
    r"making\s+(?:it|this|our|the))\b",
    re.IGNORECASE,
)

# RoBERTa-sensitive "advanced LLM syntax" tells (informational polish triggers ONLY)
_SYNTAX_TRAILING_PARTICIPLE_RE = re.compile(
    r"(?:,|—|--)\s+"
    r"(insisting|placing|casting|leaving|turning|rendering|signaling|revealing|"
    r"suggesting|offering|creating|shaping|serving|marking)"
    r"\s+(?!and\b|or\b)[A-Za-z0-9\"“'‘]",
    re.IGNORECASE,
)

_SYNTAX_OPENER_ING_RE = re.compile(
    r"^([A-Z][a-z]{2,}ing)\s+([^.;:?!]{1,140}?),"
)
_SYNTAX_OPENER_PAST_RE = re.compile(
    r"^([A-Z][a-z]{2,}ed|Driven|Drawn|Built|Torn|Caught|Born|Woven|Bound|Struck|Cast|"
    r"Forgotten|Shaken|Broken|Sworn|Held|Set)\s+"
    r"(by|with|in|on|at|to|from|into|between|among|through|across|around|over|under|"
    r"against|toward|towards|as|within|upon|for)\b([^.;:?!]{0,140}?),"
)
_SYNTAX_OPENER_ING_EXCLUDED = frozenset(
    {
        "during", "regarding", "concerning", "according", "including", "excluding",
        "pending", "notwithstanding", "interesting", "surprising", "striking",
        "nothing", "something", "everything", "anything", "morning", "evening",
        "spring", "thing", "king", "ring", "wing", "string", "ceiling", "meaning",
        "feeling", "understanding", "reasoning", "training", "learning", "writing",
        "reading", "finding", "funding", "building", "setting", "meeting", "standing",
        "timing", "scaling", "sampling", "decoding", "encoding", "modeling", "testing",
        "teaching",
    }
)
_SYNTAX_OPENER_PAST_EXCLUDED = frozenset(
    {
        "indeed", "based", "compared", "related", "united", "hundred", "thousand",
        "speed", "breed", "creed", "freed", "greed", "bleed", "steed",
    }
)
_SYNTAX_OPENER_SUBORDINATORS = frozenset(
    {
        "that", "which", "who", "whom", "whose", "when", "while", "where", "what",
        "how", "why", "if", "whether", "because", "although", "though", "since", "as",
    }
)
_SYNTAX_OPENER_MAIN_VERBS = frozenset(
    {
        "is", "are", "was", "were", "am", "be", "has", "have", "had", "does", "did",
        "can", "could", "will", "would", "shall", "should", "may", "might", "must",
        "remains", "requires", "helps", "leads", "makes", "produces", "allows",
        "creates", "causes", "means", "proves", "suggests", "shows", "reduces",
        "increases", "improves", "prevents", "becomes", "takes", "gives", "brings",
        "provides", "offers", "demands", "misses", "ignores", "overlooks",
        "solves", "avoids", "explains", "forces", "blocks", "fails", "needs",
        "means", "yields", "counts", "treats", "eliminates", "guarantees",
        "confirms", "reveals", "indicates", "generates", "resolves", "undermines",
    }
)
_SYNTAX_OPENER_PARENTHETICAL_RE = re.compile(
    r"^\s*(?:however|though|therefore|moreover|furthermore|nevertheless|indeed|"
    r"for\s+example|for\s+instance|in\s+contrast|by\s+contrast|in\s+turn|"
    r"of\s+course|on\s+the\s+other\s+hand)\s*,",
    re.IGNORECASE,
)

_SYNTAX_WITH_PARTICIPLE_RE = re.compile(
    r"(?:,|—|--)\s+with\s+([A-Za-z0-9'’-]+(?:\s+[A-Za-z0-9'’-]+){0,4})\s+([a-z]{3,}ing)\b"
)
_SYNTAX_WITH_NP_BAD_END = frozenset(
    {
        "the", "a", "an", "this", "that", "these", "those", "my", "your", "his",
        "her", "its", "our", "their", "some", "any", "no", "each", "every", "one",
        "two", "three", "many", "much", "more", "most", "few", "several", "various",
        "very", "quite", "rather", "such", "of", "in", "on", "at", "for", "to",
        "by", "from", "as", "and", "or", "but", "without", "into", "onto", "over",
        "under", "between", "among", "through", "about", "than", "like", "not",
    }
)
_SYNTAX_WITH_NP_CLAUSE_WORDS = frozenset(
    {
        "is", "are", "was", "were", "has", "have", "had", "that", "which", "who",
        "whom", "whose", "when", "while", "where", "because", "although", "though",
        "if", "whether",
    }
)
_SYNTAX_WITH_ING_EXCLUDED = frozenset(
    {
        "thing", "things", "nothing", "something", "everything", "anything",
        "morning", "evening", "spring", "ring", "king", "wing", "string", "ceiling",
        "meaning", "feeling", "understanding", "reasoning", "training", "learning",
        "writing", "reading", "hearing", "finding", "funding", "building", "setting",
        "meeting", "standing", "bearing", "framing", "planning", "warning",
        "lighting", "timing", "scaling", "sampling", "decoding", "encoding",
        "modeling", "testing", "teaching", "during", "interesting", "surprising",
        "striking", "underlying", "ongoing", "lasting", "enduring", "existing",
        "remaining", "following", "preceding", "corresponding", "resulting",
        "emerging", "growing", "mounting", "increasing", "decreasing", "varying",
        "differing", "opposing",
    }
)

# Turnitin-calibrated frontier-LLM / AI-revised discourse tells (v0.4)
# Empirically calibrated against Turnitin AI-revised highlights vs. passed student prose.
_TURNITIN_RHETORICAL_OPENER_RE = re.compile(r"^[^.!?]{15,260}\?(?:\s|$)")
_TURNITIN_EPIGRAM_ANTITHESIS_RE = re.compile(
    r",\s+not\s+(?:just\s+|merely\s+|only\s+)?[A-Za-z][A-Za-z0-9'’ -]{2,45}(?:\s+alone)?\s*(?:\([^)]+\))?\s*[.!?]\s*$",
    re.IGNORECASE,
)
_TURNITIN_TAKE_COLON_RE = re.compile(
    r"(?:^|[.!?]\s+)(?:Take|Consider)\s+[A-Za-z][A-Za-z0-9'’ -]{2,35}:\s+",
)
_TURNITIN_EXPLANATORY_COLON_RE = re.compile(
    r"(?<!\bhttp)(?<!\bhttps)(?<!\be\.g)(?<!\bi\.e):\s+[a-z]",
)
_TURNITIN_METAPHOR_IDIOM_RE = re.compile(
    r"\b(?:shuts?\s+that\s+door|closes?\s+off|carv(?:e|es|ed|ing)\s+up|dislodg(?:e|es|ed|ing)|"
    r"get(?:s|ting)?\s+past|bit(?:e|es|ing)\s+the\s+bullet|carrying\s+[^.!?]{1,40}\balone\b|"
    r"opens?\s+the\s+door\s+to|lays?\s+bare|cuts?\s+through|paves?\s+the\s+way)\b",
    re.IGNORECASE,
)
_TURNITIN_COINED_HYPHEN_RE = re.compile(
    r"\b([a-z]{3,}-(?:blind|proof|free|driven|based|oriented|centric|heavy|rich|ready|resistant|averse|citing|sufficiency|hocness))\b",
    re.IGNORECASE,
)
_TURNITIN_HYPHEN_WHITELIST = frozenset(
    {
        "pain-free",
        "evidence-based",
        "rule-based",
        "self-driven",
        "data-driven",
        "case-based",
        "time-based",
        "risk-free",
        "error-free",
        "cost-free",
        "user-centric",
    }
)

_ECHO_STOPWORDS = frozenset(
    {
        "the", "a", "an", "of", "in", "to", "and", "or", "for", "on", "with", "by",
        "at", "from", "as", "is", "are", "was", "were", "be", "been", "being", "that",
        "this", "these", "those", "it", "its", "they", "their", "them", "we", "our",
        "he", "his", "she", "her", "which", "who", "whom", "whose", "but", "not",
        "no", "nor", "so", "if", "then", "than", "when", "while", "where", "into",
        "onto", "about", "over", "under", "between", "among", "through", "during",
        "before", "after", "above", "below", "up", "down", "out", "off", "can",
        "could", "may", "might", "must", "shall", "should", "will", "would", "do",
        "does", "did", "have", "has", "had", "also", "such", "more", "most", "very",
        "much", "many", "some", "any", "each", "every", "both", "all", "other",
        "another", "one", "two", "only", "just", "even", "still", "however",
        "moreover", "furthermore", "therefore", "thus", "hence", "yet", "because",
        "although", "though", "since", "unless", "until", "whether", "there", "here",
        "what", "how", "why", "whoever", "whatever",
    }
)

_PRE_NOUN_MARKERS = frozenset(
    {
        "the", "a", "an", "this", "that", "these", "those", "my", "your", "his",
        "her", "its", "our", "their", "of", "in", "on", "at", "for", "with", "by",
        "from", "into", "onto", "about", "over", "under", "between", "among",
        "through", "during", "without", "within", "against", "toward", "towards",
        "across", "as", "such", "some", "any", "many", "several", "various", "both",
        "all", "each", "every", "other", "another", "more", "most", "few", "no",
    }
)

# Curated rhetorical/stylistic verbs commonly duplicated by LLMs across adjacent paragraphs
_UNCOMMON_VERB_STEMS: Dict[str, re.Pattern[str]] = {
    lemma: re.compile(rf"^{pattern}$", re.IGNORECASE)
    for lemma, pattern in [
        ("anchor", r"anchor(?:s|ed|ing)?"),
        ("probe", r"prob(?:e|es|ed|ing)"),
        ("dissect", r"dissect(?:s|ed|ing)?"),
        ("carve", r"carv(?:e|es|ed|ing)"),
        ("curb", r"curb(?:s|ed|ing)?"),
        ("stage", r"stag(?:e|es|ed|ing)"),
        ("falter", r"falter(?:s|ed|ing)?"),
        ("nudge", r"nudg(?:e|es|ed|ing)"),
        ("weave", r"weav(?:e|es|ing)|wove|woven"),
        ("bridge", r"bridg(?:e|es|ed|ing)"),
        ("mirror", r"mirror(?:s|ed|ing)?"),
        ("echo", r"echo(?:es|ed|ing)?"),
        ("frame", r"fram(?:e|es|ed|ing)"),
        ("ground", r"ground(?:s|ed|ing)?"),
        ("steer", r"steer(?:s|ed|ing)?"),
        ("forge", r"forg(?:e|es|ed|ing)"),
        ("spur", r"spur(?:s|red|ring)?"),
        ("hinge", r"hing(?:e|es|ed|ing)"),
        ("blur", r"blur(?:s|red|ring)?"),
        ("fold", r"fold(?:s|ed|ing)?"),
        ("fuse", r"fus(?:e|es|ed|ing)"),
        ("meld", r"meld(?:s|ed|ing)?"),
        ("pair", r"pair(?:s|ed|ing)?"),
        ("couple", r"coupl(?:e|es|ed|ing)"),
        ("align", r"align(?:s|ed|ing)?"),
        ("channel", r"channel(?:s|ed|led|ing|ling)?"),
        ("harness", r"harness(?:es|ed|ing)?"),
        ("leverage", r"leverag(?:e|es|ed|ing)"),
        ("catalyze", r"catalyz(?:e|es|ed|ing)"),
        ("underpin", r"underpin(?:s|ned|ning)?"),
        ("epitomize", r"epitomiz(?:e|es|ed|ing)"),
        ("crystallize", r"crystalliz(?:e|es|ed|ing)"),
        ("illuminate", r"illuminat(?:e|es|ed|ing)"),
        ("interrogate", r"interrogat(?:e|es|ed|ing)"),
        ("unpack", r"unpack(?:s|ed|ing)?"),
        ("elevate", r"elevat(?:e|es|ed|ing)"),
        ("orchestrate", r"orchestrat(?:e|es|ed|ing)"),
        ("navigate", r"navigat(?:e|es|ed|ing)"),
        ("span", r"span(?:s|ned|ning)?"),
        ("embody", r"embod(?:y|ies|ied|ying)"),
        ("unleash", r"unleash(?:es|ed|ing)?"),
        ("unlock", r"unlock(?:s|ed|ing)?"),
        ("spark", r"spark(?:s|ed|ing)?"),
        ("sustain", r"sustain(?:s|ed|ing)?"),
        ("uphold", r"uphold(?:s|ing)?|upheld"),
        ("champion", r"champion(?:s|ed|ing)?"),
        ("pioneer", r"pioneer(?:s|ed|ing)?"),
        ("shatter", r"shatter(?:s|ed|ing)?"),
        ("dismantle", r"dismantl(?:e|es|ed|ing)"),
        ("recast", r"recast(?:s|ing)?"),
        ("reframe", r"refram(?:e|es|ed|ing)"),
        ("reimagine", r"reimagin(?:e|es|ed|ing)"),
        ("amplify", r"amplif(?:y|ies|ied|ying)"),
        ("mitigate", r"mitigat(?:e|es|ed|ing)"),
        ("exacerbate", r"exacerbat(?:e|es|ed|ing)"),
        ("engender", r"engender(?:s|ed|ing)?"),
        ("cultivate", r"cultivat(?:e|es|ed|ing)"),
        ("permeate", r"permeat(?:e|es|ed|ing)"),
        ("entrench", r"entrench(?:es|ed|ing)?"),
        ("situate", r"situat(?:e|es|ed|ing)"),
        ("embed", r"embed(?:s|ded|ding)?"),
    ]
}

_COMMON_VERBS = frozenset(
    {
        "evaluate", "demonstrate", "integrate", "generate", "concentrate", "calculate",
        "create", "operate", "associate", "indicate", "separate", "illustrate",
        "formulate", "investigate", "violate", "accelerate", "manipulate", "regulate",
        "activate", "estimate", "relate", "state", "validate", "simulate", "coordinate",
        "recognize", "realize", "utilize", "summarize", "characterize", "emphasize",
        "optimize", "generalize", "socialize", "analyze", "prioritize", "identify",
        "classify", "specify", "clarify", "verify", "modify", "satisfy", "justify",
        "establish", "distinguish", "diminish", "publish", "accomplish", "punish",
    }
)


def _extract_uncommon_verbs(text: str) -> set[str]:
    """Extract normalized uncommon main-verb lemmas from likely verb slots."""
    found: set[str] = set()
    sents = split_sentences(text)
    for s in sents:
        tokens = re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)?", s.text)
        n_toks = len(tokens)
        for idx, tok in enumerate(tokens):
            low = tok.lower()
            prev_low = tokens[idx - 1].lower() if idx > 0 else ""
            prev2_low = tokens[idx - 2].lower() if idx > 1 else ""
            next_low = tokens[idx + 1].lower() if idx + 1 < n_toks else ""
            # Skip likely noun/modifier slots following determiners or prepositions
            # (including determiner + single adjective + noun, e.g., "an extra pair of eyes")
            if prev_low in _PRE_NOUN_MARKERS:
                continue
            if prev2_low in {"the", "a", "an", "this", "that", "these", "those", "my", "your", "his", "her", "its", "our", "their"}:
                if not low.endswith(("ed", "ing")) and next_low in {"of", "in", "on", "to", "for", "with", "that", "which", ""}:
                    continue
            if low in {"pair", "pairs", "anchor", "anchors", "frame", "frames", "ground", "grounds", "stage", "stages", "bridge", "bridges", "mirror", "mirrors", "echo", "echoes", "channel", "channels", "couple", "span"} and next_low == "of":
                continue
            # Skip mid-sentence capitalized proper nouns
            if idx > 0 and tok[0].isupper():
                continue
            matched_lemma: Optional[str] = None
            for lemma, pat in _UNCOMMON_VERB_STEMS.items():
                if pat.match(low):
                    matched_lemma = lemma
                    break
            if matched_lemma is None and len(low) >= 7:
                # Catch distinctive Latinate verb inflections (-izes/-ized, -ates/-ated, -ifies/-ified)
                m_inf = re.match(r"^([a-z]{4,})(iz|at|if)(es|ed|ies|ied)$", low)
                if m_inf:
                    stem_base = m_inf.group(1) + (
                        "ize" if m_inf.group(2) == "iz" else ("ate" if m_inf.group(2) == "at" else "ify")
                    )
                    if stem_base not in _COMMON_VERBS:
                        matched_lemma = stem_base
            if matched_lemma and matched_lemma not in _COMMON_VERBS:
                found.add(matched_lemma)
    return found


def _has_main_verb_before_subordinator(clause_text: str) -> bool:
    """Return True if a finite main-clause verb appears before any subordinator."""
    words = re.findall(r"[A-Za-z]+", clause_text.lower())
    for w in words:
        if w in _SYNTAX_OPENER_SUBORDINATORS:
            return False
        if w in _SYNTAX_OPENER_MAIN_VERBS:
            return True
    return False


def _detect_syntax_opener_participle(sent_text: str) -> Optional[str]:
    """Detect sentence-opening participial modifier clauses followed by a comma."""
    stripped = sent_text.strip()
    m_ing = _SYNTAX_OPENER_ING_RE.match(stripped)
    if m_ing:
        opener = m_ing.group(1).lower()
        pre_comma = m_ing.group(2)
        after_comma = stripped[m_ing.end() :]
        if (
            opener not in _SYNTAX_OPENER_ING_EXCLUDED
            and 1 <= count_words(pre_comma) <= 18
            and not _SYNTAX_OPENER_PARENTHETICAL_RE.match(after_comma)
            and not _has_main_verb_before_subordinator(pre_comma)
        ):
            return opener

    m_past = _SYNTAX_OPENER_PAST_RE.match(stripped)
    if m_past:
        opener = m_past.group(1).lower()
        pre_comma = f"{m_past.group(2)} {m_past.group(3)}"
        after_comma = stripped[m_past.end() :]
        if (
            opener not in _SYNTAX_OPENER_PAST_EXCLUDED
            and 1 <= count_words(pre_comma) <= 18
            and not _SYNTAX_OPENER_PARENTHETICAL_RE.match(after_comma)
            and not _has_main_verb_before_subordinator(pre_comma)
        ):
            return opener

    return None


def _detect_syntax_with_participle(sent_text: str) -> List[str]:
    """Detect mid-sentence `, with <short NP> <V-ing>` participial clauses."""
    hits: List[str] = []
    for m in _SYNTAX_WITH_PARTICIPLE_RE.finditer(sent_text):
        np_text = m.group(1).strip()
        verb = m.group(2).lower()
        if verb in _SYNTAX_WITH_ING_EXCLUDED:
            continue
        np_words = [w.lower() for w in re.findall(r"[A-Za-z0-9'’-]+", np_text)]
        if not np_words:
            continue
        if np_words[-1] in _SYNTAX_WITH_NP_BAD_END:
            continue
        if any(w in _SYNTAX_WITH_NP_CLAUSE_WORDS for w in np_words):
            continue
        hits.append(f"with {np_text.lower()} {verb}")
    return hits


def _looks_like_citation_clause(clause: str) -> bool:
    """Return True if a semicolon segment looks like a bibliographic citation entry."""
    s = clause.strip()
    if not s:
        return True
    if re.search(r"\bet\s+al\.\s*,?\s*(?:19|20)\d{2}\b", s, re.IGNORECASE):
        return True
    if re.search(r"^(?:see|cf\.|e\.g\.|i\.e\.)\s+", s, re.IGNORECASE) and re.search(r"\b(?:19|20)\d{2}[a-z]?\b", s):
        return True
    if re.search(r"\bp{1,2}\.\s*\d+", s) and re.search(r"\b(?:19|20)\d{2}[a-z]?\b", s) and count_words(s) <= 8:
        return True
    return False


def _is_balanced_semicolon_sentence(sent_text: str) -> bool:
    """Return True if a sentence uses a top-level semicolon splitting two balanced main clauses."""
    top_semis: List[int] = []
    paren_depth = 0
    bracket_depth = 0
    for idx, ch in enumerate(sent_text):
        if ch == "(":
            paren_depth += 1
        elif ch == ")" and paren_depth > 0:
            paren_depth -= 1
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]" and bracket_depth > 0:
            bracket_depth -= 1
        elif ch == ";" and paren_depth == 0 and bracket_depth == 0:
            top_semis.append(idx)

    # Exactly one top-level semicolon distinguishes binary antithesis from 3+ item semicolon lists
    if len(top_semis) != 1:
        return False

    semi_pos = top_semis[0]
    left = sent_text[:semi_pos].strip()
    right = sent_text[semi_pos + 1 :].strip()
    if _looks_like_citation_clause(left) or _looks_like_citation_clause(right):
        return False

    left_wc = count_words(left)
    right_wc = count_words(right)
    if left_wc < 4 or right_wc < 4:
        return False

    ratio = left_wc / right_wc
    return 0.55 <= ratio <= 1.8


def detect_lexical_tells(text: str, prev_text: Optional[str] = None) -> List[str]:
    """Return lightweight deterministic AI lexical-tell tags for a paragraph.

    Informational / polish trigger only — never causes a hard gibberish veto.
    """
    tells: List[str] = []

    def add(tag: str) -> None:
        if tag not in tells:
            tells.append(tag)

    # 1. High-frequency AI clichés
    for label, pat in _AI_CLICHE_PATTERNS:
        if pat.search(text):
            add(label)

    # 2. Formulaic summary openers, formal transition overuse, & RoBERTa-sensitive LLM syntax tells
    sents = split_sentences(text)
    transition_openers: List[str] = []
    for s_idx, s in enumerate(sents):
        m_sum = _SUMMARY_OPENER_RE.match(s.text)
        if m_sum:
            add(f"summary_opener:{m_sum.group(1)},")
        m_tr = _FORMAL_TRANSITION_OPEN_RE.match(s.text)
        if m_tr:
            word = m_tr.group(1).capitalize()
            transition_openers.append(word)
            if s_idx == 0:
                add(f"transition_opener:{word},")

        # 2b. Sentence-opening participial modifier clause
        opener_part = _detect_syntax_opener_participle(s.text)
        if opener_part:
            add(f"syntax_opener_participle:{opener_part}")

        # 2c. Mid-sentence `, with <short NP> <V-ing>` participial clause
        for with_hit in _detect_syntax_with_participle(s.text):
            add(f"syntax_with_participle:{with_hit}")

        # 2d. Balanced two-clause semicolon antithesis
        if _is_balanced_semicolon_sentence(s.text):
            add("syntax_balanced_semicolon")

    if len(transition_openers) >= 2:
        add(f"transition_overuse:{len(transition_openers)}x")

    # 3. Trailing -ing participle padding patterns & advanced wrap-up participles
    for m_pad in _PARTICIPLE_PADDING_RE.finditer(text):
        phrase = re.sub(r"\s+", " ", m_pad.group(1).strip().lower())
        add(f"participle_padding:{phrase}")

    for m_trail in _SYNTAX_TRAILING_PARTICIPLE_RE.finditer(text):
        verb = m_trail.group(1).strip().lower()
        add(f"syntax_trailing_participle:{verb}")

    # 4. Duplicate uncommon main verbs across adjacent paragraphs
    if prev_text and prev_text.strip():
        shared_verbs = sorted(_extract_uncommon_verbs(text) & _extract_uncommon_verbs(prev_text))
        for lemma in shared_verbs:
            add(f"duplicate_adjacent_verb:{lemma}")

    # 5. Turnitin-calibrated frontier-LLM / AI-revised discourse tells
    # Strip quoted strings so author quotations are never penalized.
    no_quotes = re.sub(r"[“\"][^”\"\n]+[”\"]", " QUOTE ", text)
    if _TURNITIN_RHETORICAL_OPENER_RE.match(text.strip()):
        add("turnitin_rhetorical_opener")
    for m_hy in _TURNITIN_COINED_HYPHEN_RE.finditer(no_quotes):
        w = m_hy.group(1).lower()
        if w not in _TURNITIN_HYPHEN_WHITELIST:
            add(f"turnitin_coined_hyphen:{w}")
    for m_met in _TURNITIN_METAPHOR_IDIOM_RE.finditer(no_quotes):
        phrase = re.sub(r"\s+", " ", m_met.group(0).strip().lower())
        add(f"turnitin_metaphor:{phrase}")
    if _TURNITIN_TAKE_COLON_RE.search(no_quotes) or len(_TURNITIN_EXPLANATORY_COLON_RE.findall(no_quotes)) >= 2:
        add("turnitin_appositive_colon")
    for s in split_sentences(no_quotes):
        if _TURNITIN_EPIGRAM_ANTITHESIS_RE.search(s.text.strip()):
            add("turnitin_epigram_antithesis")
            break

    # 6. v0.5.0 domain-general AI-revised discourse & compression tells
    author_only = _strip_citations_and_quotes(text)
    if author_only.strip():
        if _count_binary_contrasts(author_only) >= 1:
            add("turnitin_binary_contrast")
        if _count_rule_of_three(author_only) >= 1:
            add("turnitin_rule_of_three")
        for s in split_sentences(author_only):
            if _is_gerund_subject_sentence(s.text):
                add("turnitin_gerund_subject")
                break
        ai_rev = compute_ai_revised_metrics(text)
        st = ai_rev["stylometrics"]
        own_wc = len(re.findall(r"[A-Za-z]+(?:['’-][A-Za-z]+)*", author_only))
        if own_wc >= 15 and st["func_ratio"] < 0.32:
            add("turnitin_func_deficit")

    return tells


def compute_echo_overlap(curr_text: str, prev_text: Optional[str]) -> float:
    """Measure content 2-gram/3-gram containment overlap (0..1) against preceding paragraph."""
    if not prev_text or not prev_text.strip():
        return 0.0

    def content_tokens(s: str) -> List[str]:
        return [
            w
            for w in re.findall(r"[a-z0-9]+(?:['-][a-z0-9]+)*", s.lower())
            if w not in _ECHO_STOPWORDS and len(w) > 1
        ]

    tc = content_tokens(curr_text)
    tp = content_tokens(prev_text)
    ngrams_c = set(zip(tc, tc[1:])) | set(zip(tc, tc[1:], tc[2:]))
    ngrams_p = set(zip(tp, tp[1:])) | set(zip(tp, tp[1:], tp[2:]))
    if not ngrams_c or not ngrams_p:
        return 0.0
    return round(float(len(ngrams_c & ngrams_p) / len(ngrams_c)), 4)


def compute_stylometric_stats(text: str) -> Dict[str, float]:
    """Compute prose sentence-length distribution and type-token ratio (TTR)."""
    paras = [p for p in split_paragraphs(text) if p.is_prose]
    prose_text = "\n\n".join(p.text for p in paras) if paras else text
    sent_lens: List[int] = []
    for p in paras:
        for s in split_sentences(p.text, base_offset=p.start_char):
            wc = count_words(s.text)
            if wc > 0:
                sent_lens.append(wc)
    if not sent_lens and prose_text.strip():
        wc = count_words(prose_text)
        if wc > 0:
            sent_lens.append(wc)

    mean_len = round(float(np.mean(sent_lens)), 2) if sent_lens else 0.0
    std_len = round(float(np.std(sent_lens, ddof=0)), 2) if len(sent_lens) >= 2 else 0.0
    words = [w.lower() for w in re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", prose_text)]
    ttr = round(float(len(set(words)) / len(words)), 4) if words else 0.0
    return {
        "sentence_len_mean": mean_len,
        "sentence_len_std": std_len,
        "ttr": ttr,
    }


_CITATION_PAREN_RE = re.compile(
    r"\([^)\n]*(?:(?:19|20)\d{2}[a-z]?|§\s*\d|pp?\.\s*\d+|\bnote\s+\d+|\bcf\.|\b(?:ibid|ebid)\.)[^)\n]*\)",
    re.IGNORECASE,
)
_DOUBLE_QUOTED_SPAN_RE = re.compile(r"“[^”]*”|\"[^\"]*\"")

_AI_REV_AUX_WORDS = frozenset(
    {
        "am", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did",
        "can", "could", "will", "would", "shall", "should", "may", "might", "must",
        "need", "ought", "cannot", "can't", "won't", "don't", "doesn't", "didn't",
        "isn't", "aren't", "wasn't", "weren't", "hasn't", "haven't", "hadn't",
        "couldn't", "wouldn't", "shouldn't", "mightn't", "mustn't",
        "can’t", "won’t", "don’t", "doesn’t", "didn’t", "isn’t", "aren’t",
        "wasn’t", "weren’t", "hasn’t", "haven’t", "hadn’t", "couldn’t",
        "wouldn’t", "shouldn’t", "mightn’t", "mustn’t",
    }
)
_AI_REV_DET_WORDS = frozenset(
    {
        "the", "a", "an", "this", "that", "these", "those",
        "my", "your", "his", "her", "its", "our", "their",
        "some", "any", "no", "every", "each", "either", "neither",
        "much", "many", "more", "most", "few", "several", "all", "both",
        "such", "what", "which", "whose", "another",
    }
)
_AI_REV_HEDGE_WORDS = frozenset(
    {
        "may", "might", "could", "would", "seem", "seems", "seemed",
        "appear", "appears", "appeared", "perhaps", "maybe", "possibly",
        "probably", "likely", "unlikely", "roughly", "somewhat", "largely",
        "mostly", "partly", "partially", "often", "sometimes", "usually",
        "typically", "generally", "tend", "tends", "tended", "suggest",
        "suggests", "suggested", "indicate", "indicates", "argue", "argues",
        "claim", "claims", "suppose", "assume", "presume", "apparent",
        "apparently", "plausibly", "plausible", "arguably",
    }
)
_AI_REV_FUNC_WORDS = (
    _AI_REV_AUX_WORDS
    | _AI_REV_DET_WORDS
    | frozenset(
        {
            "in", "on", "at", "to", "from", "by", "with", "of", "for", "as",
            "into", "onto", "upon", "about", "over", "under", "above", "below",
            "between", "among", "through", "during", "before", "after", "against",
            "without", "within", "toward", "towards", "across", "around", "behind",
            "beyond", "near", "off", "out", "up", "down",
            "and", "or", "but", "nor", "so", "yet", "than",
            "if", "unless", "until", "while", "although", "though", "since",
            "because", "whether", "where", "when", "why", "how", "once", "whereas",
            "not", "very", "too", "only", "just", "also", "even", "still",
            "already", "now", "then", "here", "there",
            "i", "me", "mine", "myself", "we", "us", "ours", "ourselves",
            "you", "yours", "yourself", "he", "him", "himself", "she", "hers",
            "herself", "it", "itself", "they", "them", "theirs", "themselves",
            "who", "whom", "whoever", "whatever", "one", "ones", "someone",
            "anyone", "everyone", "nobody", "nothing", "something", "anything",
            "everything", "else",
        }
    )
)
_AI_REV_FIRST_PERSON = frozenset({"i", "we", "my", "our", "me", "us"})
_AI_REV_NOM_RE = re.compile(r"(?:tion|sion|ment|ness|ity|ance|ence)s?$", re.IGNORECASE)
_AI_REV_PRON_OPENERS = frozenset(
    {"i", "we", "you", "he", "she", "it", "they", "this", "that", "these", "those", "there", "here"}
)
_AI_REV_SUB_OPENERS = frozenset(
    {
        "if", "when", "while", "since", "because", "although", "though",
        "unless", "whereas", "even", "once", "given", "whether", "until",
        "after", "before", "as",
    }
)
_BINARY_CONTRAST_RE = re.compile(
    r"(?:\brather\s+than\b|\beither\b[^.!?]{1,60}\bor\b|\bboth\b[^.!?]{1,60}\band\b|\bnot\s+(?:just|only|merely)\b|,\s+while\b)",
    re.IGNORECASE,
)
_RULE_OF_THREE_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9'’-]{1,25}(?:\s+[A-Za-z0-9'’-]{1,20}){0,3}),\s+"
    r"([A-Za-z][A-Za-z0-9'’-]{1,25}(?:\s+[A-Za-z0-9'’-]{1,20}){0,3}),\s+"
    r"(?:and|or|and/or)\s+"
    r"([A-Za-z][A-Za-z0-9'’-]{1,25}(?:\s+[A-Za-z0-9'’-]{1,20}){0,3})\b"
)
_TRIAD_CLAUSE_STOPWORDS = frozenset(
    {
        "if", "when", "while", "because", "although", "though", "since", "that", "which",
        "who", "whom", "whose", "is", "are", "was", "were", "has", "have", "had",
        "do", "does", "did", "can", "could", "will", "would", "shall", "should",
        "may", "might", "must", "however", "therefore", "moreover", "furthermore",
    }
)
_GERUND_SUBJECT_FINITE_VERBS = _SYNTAX_OPENER_MAIN_VERBS | frozenset(
    {
        "turns", "leaves", "keeps", "avoids", "solves", "explains", "forces",
        "blocks", "fails", "needs", "yields", "counts", "treats", "puts", "lets",
        "removes", "collapses", "preserves", "restores", "undermines", "invites",
        "misses", "ignores", "overlooks", "eliminates", "guarantees", "confirms",
        "generates", "resolves",
    }
)
_GERUND_SUBJECT_EXCLUDED = _SYNTAX_OPENER_ING_EXCLUDED | frozenset(
    {"fighting", "working", "living", "thinking", "looking", "getting", "making"}
)


def _strip_citations_and_quotes(text: str) -> str:
    """Strip double-quoted spans and narrow citation parentheticals, keeping substantive parentheticals."""
    # Apply within single-paragraph / newline-bounded chunks so an unmatched quote cannot span paragraphs
    chunks = re.split(r"(\n\s*\n)", text)
    cleaned: List[str] = []
    for idx, ch in enumerate(chunks):
        if idx % 2 == 1:
            cleaned.append(ch)
            continue
        c = _DOUBLE_QUOTED_SPAN_RE.sub(" ", ch)
        c = _CITATION_PAREN_RE.sub(" ", c)
        cleaned.append(c)
    return "".join(cleaned)


def _count_binary_contrasts(author_text: str) -> int:
    return len(_BINARY_CONTRAST_RE.findall(author_text))


def _count_rule_of_three(author_text: str) -> int:
    count = 0
    for m in _RULE_OF_THREE_RE.finditer(author_text):
        parts = [m.group(1), m.group(2), m.group(3)]
        bad = False
        for part in parts:
            ws = [w.lower() for w in re.findall(r"[A-Za-z]+", part)]
            if not ws or ws[0] in _TRIAD_CLAUSE_STOPWORDS or any(w in _TRIAD_CLAUSE_STOPWORDS for w in ws):
                bad = True
                break
        if not bad:
            count += 1
    return count


def _is_gerund_subject_sentence(sent_text: str) -> bool:
    stripped = sent_text.strip()
    m = re.match(r"^([A-Z][a-z]{2,}ing)\s+([^.;:?!]{1,160}?)(?:[,.;:?!]|$)", stripped)
    if not m:
        return False
    opener = m.group(1).lower()
    if opener in _GERUND_SUBJECT_EXCLUDED:
        return False
    rest_words = [w.lower() for w in re.findall(r"[A-Za-z]+", m.group(2))]
    return any(w in _GERUND_SUBJECT_FINITE_VERBS for w in rest_words[:14])


def _zero_stylometrics() -> Dict[str, float]:
    return {
        "func_ratio": 0.0,
        "aux_ratio": 0.0,
        "det_ratio": 0.0,
        "hedge_ratio": 0.0,
        "mean_word_len": 0.0,
        "consec_long_ratio": 0.0,
        "hyphen_per_sent": 0.0,
        "pron_opener_rate": 0.0,
        "sub_opener_rate": 0.0,
        "sent_len_cv": 0.0,
        "bin_contrast_per_sent": 0.0,
        "triad_per_sent": 0.0,
        "gerund_opener_rate": 0.0,
        "short4_ratio": 0.0,
        "nom_ratio": 0.0,
        "first_person_rate": 0.0,
        "commas_per_sent": 0.0,
        "long_sent_ratio": 0.0,
    }


def resolve_ai_revised_priors(
    priors: Optional[Dict[str, float]] = None,
    sample_style: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    """Resolve Axis 2 reference priors: defaults -> calibration-file overrides -> clamped sample shifts."""
    resolved = dict(DEFAULT_AI_REVISED_PRIORS)
    if priors:
        for k, v in priors.items():
            if k in resolved and v is not None:
                resolved[k] = float(v)
    if sample_style:
        src = sample_style.get("stylometrics", sample_style)
        if src.get("func_ratio") is not None:
            resolved["f_ref"] = round(float(np.clip(float(src["func_ratio"]), 0.34, 0.45)), 4)
        if src.get("aux_ratio") is not None:
            resolved["a_ref"] = round(float(np.clip(float(src["aux_ratio"]), 0.04, 0.08)), 4)
        if src.get("mean_word_len") is not None:
            resolved["w_ref"] = round(float(np.clip(float(src["mean_word_len"]), 4.9, 5.6)), 4)
        if src.get("consec_long_ratio") is not None:
            resolved["c_ref"] = round(float(np.clip(float(src["consec_long_ratio"]), 0.10, 0.18)), 4)
        if src.get("pron_opener_rate") is not None:
            resolved["p_ref"] = round(float(np.clip(float(src["pron_opener_rate"]), 0.10, 0.25)), 4)
        if src.get("short4_ratio") is not None:
            resolved["s4_ref"] = round(float(np.clip(float(src["short4_ratio"]), 0.42, 0.54)), 4)
        if src.get("nom_ratio") is not None:
            resolved["nom_ref"] = round(float(np.clip(float(src["nom_ratio"]), 0.03, 0.06)), 4)
        if src.get("first_person_rate") is not None:
            resolved["fp_ref"] = round(float(np.clip(float(src["first_person_rate"]), 0.005, 0.03)), 4)
        if src.get("commas_per_sent") is not None:
            resolved["comma_ref"] = round(float(np.clip(float(src["commas_per_sent"]), 1.0, 1.8)), 4)
    return resolved


def compute_ai_revised_metrics(
    text: str,
    sample_style: Optional[Dict[str, Any]] = None,
    span_metrics: Optional[Dict[str, Any]] = None,
    priors: Optional[Dict[str, float]] = None,
    sweet_spot_ppl_max: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute domain-general author-prose stylometrics, AI-revised risk, and Pangram alignment risk (0..100)."""
    paras = [p for p in split_paragraphs(text) if p.is_prose]
    if not paras:
        return {"stylometrics": _zero_stylometrics(), "ai_revised_risk": 0.0, "pangram_alignment_risk": 0.0}

    author_paras: List[str] = []
    sent_lens: List[int] = []
    for p in paras:
        for s in split_sentences(p.text):
            wc = count_words(s.text)
            if wc > 0:
                sent_lens.append(wc)
        stripped_p = _strip_citations_and_quotes(p.text)
        stripped_p = re.sub(r"\s+", " ", stripped_p).strip()
        if stripped_p:
            author_paras.append(stripped_p)

    author_text = "\n\n".join(author_paras)
    own_words = re.findall(r"[A-Za-z]+(?:['’-][A-Za-z]+)*", author_text)
    if not own_words:
        return {"stylometrics": _zero_stylometrics(), "ai_revised_risk": 0.0, "pangram_alignment_risk": 0.0}

    n_words = len(own_words)
    low_words = [w.lower() for w in own_words]
    func_ratio = sum(1 for w in low_words if w in _AI_REV_FUNC_WORDS) / n_words
    aux_ratio = sum(1 for w in low_words if w in _AI_REV_AUX_WORDS) / n_words
    det_ratio = sum(1 for w in low_words if w in _AI_REV_DET_WORDS) / n_words
    hedge_ratio = sum(1 for w in low_words if w in _AI_REV_HEDGE_WORDS) / n_words
    mean_word_len = sum(len(w) for w in own_words) / n_words
    consec_long_ratio = (
        sum(1 for idx in range(n_words - 1) if len(own_words[idx]) >= 6 and len(own_words[idx + 1]) >= 6)
        / (n_words - 1)
        if n_words >= 2
        else 0.0
    )
    short4_ratio = sum(1 for w in own_words if len(w) <= 4) / n_words
    nom_ratio = sum(1 for w in own_words if len(w) >= 7 and _AI_REV_NOM_RE.search(w)) / n_words
    first_person_rate = sum(1 for w in low_words if w in _AI_REV_FIRST_PERSON) / n_words

    if len(sent_lens) >= 2 and float(np.mean(sent_lens)) > 0:
        sent_len_cv = float(np.std(sent_lens, ddof=0) / np.mean(sent_lens))
    else:
        sent_len_cv = 0.0
    long_sent_ratio = sum(1 for wc in sent_lens if wc >= 30) / len(sent_lens) if sent_lens else 0.0

    author_sents: List[str] = []
    for ap in author_paras:
        for s in split_sentences(ap):
            if count_words(s.text) > 0:
                author_sents.append(s.text)

    n_asents = max(1, len(author_sents))
    pron_openers = 0
    sub_openers = 0
    gerund_openers = 0
    for s_txt in author_sents:
        m_first = re.match(r"^[\s\x22“'‘(\[—-]*([A-Za-z]+)", s_txt)
        if not m_first:
            continue
        fw = m_first.group(1)
        fw_low = fw.lower()
        if fw_low in _AI_REV_PRON_OPENERS:
            pron_openers += 1
        if fw_low in _AI_REV_SUB_OPENERS:
            sub_openers += 1
        if (
            fw[0].isupper()
            and len(fw) >= 5
            and fw_low.endswith("ing")
            and fw_low not in _SYNTAX_OPENER_ING_EXCLUDED
            and (_detect_syntax_opener_participle(s_txt) is not None or _is_gerund_subject_sentence(s_txt))
        ):
            gerund_openers += 1

    pron_opener_rate = pron_openers / n_asents if author_sents else 0.0
    sub_opener_rate = sub_openers / n_asents if author_sents else 0.0
    gerund_opener_rate = gerund_openers / n_asents if author_sents else 0.0

    hyphen_matches = re.findall(r"\b[A-Za-z]{2,}(?:-[A-Za-z]{2,})+\b", author_text)
    hyphen_per_sent = len(hyphen_matches) / n_asents if author_sents else 0.0
    commas_per_sent = author_text.count(",") / n_asents if author_sents else 0.0
    bin_contrast_per_sent = _count_binary_contrasts(author_text) / n_asents if author_sents else 0.0
    triad_per_sent = _count_rule_of_three(author_text) / n_asents if author_sents else 0.0

    stylometrics = {
        "func_ratio": round(float(func_ratio), 4),
        "aux_ratio": round(float(aux_ratio), 4),
        "det_ratio": round(float(det_ratio), 4),
        "hedge_ratio": round(float(hedge_ratio), 4),
        "mean_word_len": round(float(mean_word_len), 4),
        "consec_long_ratio": round(float(consec_long_ratio), 4),
        "hyphen_per_sent": round(float(hyphen_per_sent), 4),
        "pron_opener_rate": round(float(pron_opener_rate), 4),
        "sub_opener_rate": round(float(sub_opener_rate), 4),
        "sent_len_cv": round(float(sent_len_cv), 4),
        "bin_contrast_per_sent": round(float(bin_contrast_per_sent), 4),
        "triad_per_sent": round(float(triad_per_sent), 4),
        "gerund_opener_rate": round(float(gerund_opener_rate), 4),
        "short4_ratio": round(float(short4_ratio), 4),
        "nom_ratio": round(float(nom_ratio), 4),
        "first_person_rate": round(float(first_person_rate), 4),
        "commas_per_sent": round(float(commas_per_sent), 4),
        "long_sent_ratio": round(float(long_sent_ratio), 4),
    }

    ref = resolve_ai_revised_priors(priors=priors, sample_style=sample_style)
    func_def = float(np.clip((ref["f_ref"] - func_ratio) / 0.16, 0.0, 1.0))
    aux_def = float(np.clip((ref["a_ref"] - aux_ratio) / 0.045, 0.0, 1.0))
    wlen_exc = float(np.clip((mean_word_len - ref["w_ref"]) / 0.90, 0.0, 1.0))
    clong_exc = float(np.clip((consec_long_ratio - ref["c_ref"]) / 0.12, 0.0, 1.0))
    pron_def = float(np.clip((ref["p_ref"] - pron_opener_rate) / 0.16, 0.0, 1.0))
    hyph_exc = float(np.clip((hyphen_per_sent - ref["hyph_ref"]) / 0.65, 0.0, 1.0))
    disc_tells = float(
        np.clip(bin_contrast_per_sent * 2.5 + triad_per_sent * 3.0 + gerund_opener_rate * 2.0, 0.0, 1.0)
    )

    s4_def = float(np.clip((ref["s4_ref"] - short4_ratio) / 0.14, 0.0, 1.0))
    nom_exc = float(np.clip((nom_ratio - ref["nom_ref"]) / 0.045, 0.0, 1.0))
    fp_def = float(np.clip((ref["fp_ref"] - first_person_rate) / 0.020, 0.0, 1.0))
    comma_def = float(np.clip((ref["comma_ref"] - commas_per_sent) / 1.00, 0.0, 1.0))
    longs_exc = float(np.clip((long_sent_ratio - 0.35) / 0.45, 0.0, 1.0))

    legacy = (
        0.24 * func_def
        + 0.18 * aux_def
        + 0.14 * wlen_exc
        + 0.14 * clong_exc
        + 0.10 * pron_def
        + 0.10 * hyph_exc
        + 0.10 * disc_tells
    ) * 100.0

    pg_align = (
        0.22 * wlen_exc
        + 0.18 * clong_exc
        + 0.16 * s4_def
        + 0.14 * func_def
        + 0.12 * fp_def
        + 0.08 * comma_def
        + 0.05 * nom_exc
        + 0.05 * hyph_exc
    ) * 100.0

    base = 0.50 * legacy + 0.50 * pg_align + 4.0 * longs_exc

    if span_metrics is not None:
        rank1k = float(span_metrics.get("rank1000plus_pct") or 0.0)
        ppl_val = span_metrics.get("ppl")
        ss_max = float(
            sweet_spot_ppl_max if sweet_spot_ppl_max is not None else DEFAULT_THRESHOLDS["sweet_spot_ppl_max"]
        )
        if rank1k > 2.5 and ((ppl_val is not None and float(ppl_val) > ss_max) or func_ratio < 0.32):
            base += 8.0

    ai_revised_risk = round(float(np.clip(base, 0.0, 100.0)), 2)
    pangram_alignment_risk = round(float(np.clip(pg_align, 0.0, 100.0)), 2)
    return {
        "stylometrics": stylometrics,
        "ai_revised_risk": ai_revised_risk,
        "pangram_alignment_risk": pangram_alignment_risk,
    }


def load_calibration_file(path_str: str) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Load optional calibration JSON with `thresholds` and/or `priors` overrides."""
    p = Path(path_str)
    if not p.exists():
        raise FileNotFoundError(f"Calibration file not found: {path_str}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Calibration file must contain a JSON object")
    thresh_overrides: Dict[str, float] = {}
    prior_overrides: Dict[str, float] = {}
    if isinstance(raw.get("thresholds"), dict):
        for k, v in raw["thresholds"].items():
            if (k in DEFAULT_THRESHOLDS or k == "amber_ai_revised_risk") and v is not None:
                thresh_overrides[k] = float(v)
    if isinstance(raw.get("priors"), dict):
        for k, v in raw["priors"].items():
            if k in DEFAULT_AI_REVISED_PRIORS and v is not None:
                prior_overrides[k] = float(v)
    return thresh_overrides, prior_overrides


def compute_stylometric_distance(
    target_doc: Dict[str, Any],
    target_style: Dict[str, float],
    sample_baseline: Dict[str, Any],
) -> Dict[str, Any]:
    """Compare target document stylometrics + predictability metrics against human sample."""
    t_ppl = target_doc.get("ppl")
    s_ppl = sample_baseline.get("ppl")
    ppl_delta = round(float(t_ppl - s_ppl), 2) if (t_ppl is not None and s_ppl is not None) else None

    t_top10 = target_doc.get("top10_pct")
    s_top10 = sample_baseline.get("top10_pct")
    top10_delta = (
        round(float(t_top10 - s_top10), 2) if (t_top10 is not None and s_top10 is not None) else None
    )

    t_mean = target_style["sentence_len_mean"]
    s_mean = float(sample_baseline.get("sentence_len_mean", 0.0))
    d_mean = round(t_mean - s_mean, 2)

    t_std = target_style["sentence_len_std"]
    s_std = float(sample_baseline.get("sentence_len_std", 0.0))
    d_std = round(t_std - s_std, 2)

    t_ttr = target_style["ttr"]
    s_ttr = float(sample_baseline.get("ttr", 0.0))
    d_ttr = round(t_ttr - s_ttr, 4)

    t_stylo = target_doc.get("stylometrics") or target_style.get("stylometrics") or target_style
    s_stylo = sample_baseline.get("stylometrics") or sample_baseline

    def _pair_delta(key: str) -> Optional[Dict[str, float]]:
        if key in t_stylo and key in s_stylo and t_stylo[key] is not None and s_stylo[key] is not None:
            tv = round(float(t_stylo[key]), 4)
            sv = round(float(s_stylo[key]), 4)
            return {"target": tv, "sample": sv, "delta": round(tv - sv, 4)}
        return None

    extra_fields: Dict[str, Any] = {}
    for k in (
        "func_ratio",
        "aux_ratio",
        "mean_word_len",
        "consec_long_ratio",
        "hyphen_per_sent",
        "pron_opener_rate",
        "sent_len_cv",
        "short4_ratio",
        "nom_ratio",
        "first_person_rate",
        "commas_per_sent",
        "long_sent_ratio",
    ):
        pd = _pair_delta(k)
        if pd is not None:
            extra_fields[k] = pd

    ppl_str = f"{ppl_delta:+.2f}" if ppl_delta is not None else "n/a"
    top10_str = f"{top10_delta:+.2f}pp" if top10_delta is not None else "n/a"
    extra_summary = ""
    if "func_ratio" in extra_fields and "aux_ratio" in extra_fields:
        fr = extra_fields["func_ratio"]
        ar = extra_fields["aux_ratio"]
        extra_summary = (
            f", func {fr['target']:.3f} vs {fr['sample']:.3f} ({fr['delta']:+.3f}), "
            f"aux {ar['target']:.3f} vs {ar['sample']:.3f} ({ar['delta']:+.3f})"
        )
    summary = (
        f"vs sample: PPL {ppl_str}, Top-10% {top10_str}, "
        f"sent_len {t_mean:.1f}±{t_std:.1f} vs {s_mean:.1f}±{s_std:.1f} "
        f"(delta {d_mean:+.1f}/{d_std:+.1f}), "
        f"TTR {t_ttr:.3f} vs {s_ttr:.3f} (delta {d_ttr:+.3f}){extra_summary}"
    )

    return {
        "ppl_delta": ppl_delta,
        "top10_pct_delta": top10_delta,
        "sentence_len_mean": {"target": t_mean, "sample": s_mean, "delta": d_mean},
        "sentence_len_std": {"target": t_std, "sample": s_std, "delta": d_std},
        "ttr": {"target": t_ttr, "sample": s_ttr, "delta": d_ttr},
        **extra_fields,
        "summary": summary,
    }


class MLXDetectorEngine:
    """Loads MLX 4-bit Base + Instruct models once and scores arbitrary texts."""

    def __init__(
        self,
        performer_model_id: str = DEFAULT_PERFORMER_MODEL,
        observer_model_id: Optional[str] = DEFAULT_OBSERVER_MODEL,
        single_model: bool = False,
        preset: str = "fast",
        max_chunk_tokens: int = 1024,
        chunk_stride: int = 512,
        vocab_block_tokens: int = 64,
    ) -> None:
        self.performer_model_id = performer_model_id
        self.observer_model_id = None if single_model else observer_model_id
        self.single_model = single_model or (self.observer_model_id is None)
        self.preset = preset
        self.max_chunk_tokens = max_chunk_tokens
        self.chunk_stride = chunk_stride
        self.vocab_block_tokens = vocab_block_tokens

        t0 = time.perf_counter()
        # Import lazily so --help is instant
        import mlx.core as mx
        from mlx_lm import load as mlx_load

        self.mx = mx
        # Suppress any stdout chatter from transformers / mlx_lm during load
        with contextlib.redirect_stdout(sys.stderr):
            self.perf_model, self.perf_tok = mlx_load(self.performer_model_id)
            if not self.single_model:
                self.obs_model, self.obs_tok = mlx_load(self.observer_model_id)
            else:
                self.obs_model, self.obs_tok = None, None
        self.load_seconds = round(time.perf_counter() - t0, 3)

        # Verify tokenizer compatibility in dual-model mode
        self._hf_tok = getattr(self.perf_tok, "_tokenizer", self.perf_tok)
        if not self.single_model:
            obs_hf = getattr(self.obs_tok, "_tokenizer", self.obs_tok)
            if self._hf_tok.get_vocab() != obs_hf.get_vocab():
                raise ValueError(
                    f"Tokenizer vocabulary mismatch between performer ({self.performer_model_id}) "
                    f"and observer ({self.observer_model_id}). Use a matched Base + Instruct pair."
                )

    def _tokenize_with_offsets(self, text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
        """Return (token_ids, offset_mapping) for exact token->char alignment."""
        enc = self._hf_tok(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        ids = list(enc["input_ids"])
        offsets = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
        return ids, offsets

    def trim_prefix_to_max_tokens(
        self,
        prefix_text: str,
        max_prefix_tokens: int = DEFAULT_MAX_PREFIX_TOKENS,
    ) -> Tuple[str, int, bool]:
        """Trim preceding left context from the left to at most `max_prefix_tokens` tokens.

        Trims cleanly on a paragraph or sentence boundary when possible so `compare`
        remains O(1) even on 5,000+ word documents while matching full-doc chunk overlap.
        Returns (trimmed_prefix, token_count, was_trimmed).
        """
        if not prefix_text or not prefix_text.strip() or max_prefix_tokens <= 0:
            return "", 0, bool(prefix_text and prefix_text.strip())

        ids, offsets = self._tokenize_with_offsets(prefix_text)
        if len(ids) <= max_prefix_tokens:
            return prefix_text, len(ids), False

        # Keep the last `max_prefix_tokens` tokens by locating the char start offset
        cut_tok_idx = len(ids) - max_prefix_tokens
        cut_char = offsets[cut_tok_idx][0]

        # Try snapping forward to the next paragraph boundary or sentence boundary within 25% window
        max_snap = cut_char + max(0, (len(prefix_text) - cut_char) // 4)
        para_break = prefix_text.find("\n\n", cut_char, max_snap)
        if para_break != -1:
            cut_char = para_break + 2
        else:
            m_sent = re.search(r"[.!?]\s+", prefix_text[cut_char:max_snap])
            if m_sent:
                cut_char = cut_char + m_sent.end()

        trimmed = prefix_text[cut_char:]
        if not trimmed.strip():
            trimmed = prefix_text[offsets[cut_tok_idx][0]:]
        trimmed_ids, _ = self._tokenize_with_offsets(trimmed)
        return trimmed, len(trimmed_ids), True

    def _score_tokens(
        self,
        token_ids: List[int],
        score_from_token_idx: int = 0,
    ) -> Dict[str, np.ndarray]:
        """
        Compute per-token arrays aligned to token_ids[1:] (length N - 1):
          - nll_perf: float32 array of -log P_instruct(x_t | x_<t)
          - nll_obs:  float32 array of -log P_base(x_t | x_<t) (or NaN if single_model)
          - xppl:     float32 array of -sum_v P_base(v) log P_instruct(v) (or NaN if single_model)
          - ranks:    int32 array of 0-indexed rank of x_t under instruct logits
        Positions `< score_from_token_idx` (prefix-only context) condition the forward pass
        but skip vocabulary softmax/rank/cross-entropy math for speed and low memory.
        """
        mx = self.mx
        n = len(token_ids)
        if n < 2:
            return {
                "nll_perf": np.zeros(0, dtype=np.float32),
                "nll_obs": np.zeros(0, dtype=np.float32),
                "xppl": np.zeros(0, dtype=np.float32),
                "var_obs": np.zeros(0, dtype=np.float32),
                "mu_perf": np.zeros(0, dtype=np.float32),
                "var_perf": np.zeros(0, dtype=np.float32),
                "ranks": np.zeros(0, dtype=np.int32),
            }

        m = n - 1  # number of scored target positions (indices 1..n-1)
        min_target_pos = max(0, min(m, int(score_from_token_idx)))
        nll_perf = np.full(m, np.nan, dtype=np.float32)
        nll_obs = np.full(m, np.nan, dtype=np.float32)
        xppl = np.full(m, np.nan, dtype=np.float32)
        var_obs = np.full(m, np.nan, dtype=np.float32)
        mu_perf = np.full(m, np.nan, dtype=np.float32)
        var_perf = np.full(m, np.nan, dtype=np.float32)
        ranks = np.full(m, -1, dtype=np.int32)

        # Build overlapping chunks covering token_ids[0..n]
        chunks: List[Tuple[int, int, int]] = []  # (chunk_start, chunk_end, score_from_rel)
        if n <= self.max_chunk_tokens:
            chunks.append((0, n, min_target_pos))
        else:
            start = 0
            covered_targets = 0
            while covered_targets < m:
                end = min(start + self.max_chunk_tokens, n)
                # target index `t` in global `0..m-1` corresponds to predicting token_ids[t+1]
                # from position `t` in global coordinates, which is `t - start` in chunk logits.
                chunk_target_end = end - 1
                if chunk_target_end > min_target_pos:
                    eff_global_start = max(covered_targets, min_target_pos)
                    score_from_rel = eff_global_start - start
                    chunks.append((start, end, score_from_rel))
                covered_targets = chunk_target_end
                if end == n:
                    break
                start = max(0, end - (self.max_chunk_tokens - self.chunk_stride))

        blk = self.vocab_block_tokens
        for c_start, c_end, score_from_rel in chunks:
            chunk_ids = token_ids[c_start:c_end]
            L_pred = len(chunk_ids) - 1
            if score_from_rel >= L_pred:
                continue
            x = mx.array([chunk_ids], dtype=mx.int32)
            # Logits shape: (1, L, V), predict next token at positions 0..L-2
            lp_full = self.perf_model(x)[0, :-1, :]  # (L-1, V)
            if not self.single_model and self.obs_model is not None:
                lo_full = self.obs_model(x)[0, :-1, :]  # (L-1, V)
            else:
                lo_full = None

            targets_chunk = mx.array(chunk_ids[1:], dtype=mx.int32)

            for b_start in range(score_from_rel, L_pred, blk):
                b_end = min(b_start + blk, L_pred)
                lp = lp_full[b_start:b_end, :].astype(mx.float32)
                tgt = targets_chunk[b_start:b_end]

                # Instruct log-softmax and target NLL
                lse_p = mx.logsumexp(lp, axis=-1, keepdims=True)
                log_p = lp - lse_p
                tgt_idx = tgt[:, None]
                tgt_log_p = mx.take_along_axis(log_p, tgt_idx, axis=-1)[:, 0]
                b_nll_perf = -tgt_log_p

                # Exact 0-indexed rank: count of vocab entries with logit > target logit
                tgt_logit = mx.take_along_axis(lp, tgt_idx, axis=-1)
                b_ranks = mx.sum(lp > tgt_logit, axis=-1).astype(mx.int32)

                # Self-curvature analytical expectation and variance under P_perf
                p_p = mx.exp(log_p)
                b_mu_perf = mx.sum(p_p * log_p, axis=-1)
                diff_p = log_p - b_mu_perf[:, None]
                b_var_perf = mx.maximum(0.0, mx.sum(p_p * (diff_p * diff_p), axis=-1))

                if lo_full is not None:
                    lo = lo_full[b_start:b_end, :].astype(mx.float32)
                    lse_o = mx.logsumexp(lo, axis=-1, keepdims=True)
                    log_o = lo - lse_o
                    p_o = mx.exp(log_o)
                    b_nll_obs = -mx.take_along_axis(log_o, tgt_idx, axis=-1)[:, 0]
                    # Cross-entropy H(P_obs, P_perf) = -sum_v P_obs(v) log P_perf(v) = -mu_obs
                    b_mu_obs = mx.sum(p_o * log_p, axis=-1)
                    b_xppl = -b_mu_obs
                    diff_o = log_p - b_mu_obs[:, None]
                    b_var_obs = mx.maximum(0.0, mx.sum(p_o * (diff_o * diff_o), axis=-1))
                    mx.eval(b_nll_perf, b_ranks, b_mu_perf, b_var_perf, b_nll_obs, b_xppl, b_var_obs)
                else:
                    b_nll_obs = None
                    b_xppl = None
                    b_var_obs = None
                    mx.eval(b_nll_perf, b_ranks, b_mu_perf, b_var_perf)

                g_start = c_start + b_start
                g_end = c_start + b_end
                nll_perf[g_start:g_end] = np.array(b_nll_perf, dtype=np.float32)
                ranks[g_start:g_end] = np.array(b_ranks, dtype=np.int32)
                mu_perf[g_start:g_end] = np.array(b_mu_perf, dtype=np.float32)
                var_perf[g_start:g_end] = np.array(b_var_perf, dtype=np.float32)
                if b_nll_obs is not None and b_xppl is not None and b_var_obs is not None:
                    nll_obs[g_start:g_end] = np.array(b_nll_obs, dtype=np.float32)
                    xppl[g_start:g_end] = np.array(b_xppl, dtype=np.float32)
                    var_obs[g_start:g_end] = np.array(b_var_obs, dtype=np.float32)

            # Release per-chunk GPU buffers promptly
            del lp_full, lo_full, x, targets_chunk

        return {
            "nll_perf": nll_perf,
            "nll_obs": nll_obs,
            "xppl": xppl,
            "var_obs": var_obs,
            "mu_perf": mu_perf,
            "var_perf": var_perf,
            "ranks": ranks,
        }

    def _compute_span_metrics(
        self,
        text: str,
        token_ids: List[int],
        offsets: List[Tuple[int, int]],
        arrays: Dict[str, np.ndarray],
        span_start: int,
        span_end: int,
        sentences_in_span: Optional[List[SpanRecord]] = None,
    ) -> Dict[str, Any]:
        """Aggregate metrics over all scored tokens whose offset lies inside [span_start, span_end]."""
        # Scored token `k` in arrays corresponds to token_ids[k + 1] with offset offsets[k + 1]
        idxs = [
            k
            for k in range(len(arrays["nll_perf"]))
            if offsets[k + 1][1] > span_start and offsets[k + 1][0] < span_end
        ]
        word_count = count_words(text[span_start:span_end])
        if not idxs:
            return {
                "word_count": word_count,
                "token_count": 0,
                "binoculars_score": None,
                "fast_detect_z": None,
                "self_curvature_z": None,
                "ppl": None,
                "base_ppl": None,
                "log_ppl": None,
                "cross_entropy": None,
                "top10_pct": 0.0,
                "rank11_100_pct": 0.0,
                "rank101_1000_pct": 0.0,
                "rank1000plus_pct": 0.0,
                "sentence_count": len(sentences_in_span) if sentences_in_span else 0,
                "sentence_nll_std": None,
                "sentence_ppl_std": None,
                "hot_sentences": [],
                "longest_top10_runs": [],
            }

        idx_arr = np.array(idxs, dtype=np.int32)
        nll_p = arrays["nll_perf"][idx_arr]
        rk = arrays["ranks"][idx_arr]

        mean_nll_p = float(np.mean(nll_p))
        ppl = float(math.exp(min(mean_nll_p, 20.0)))

        if not self.single_model:
            nll_o = arrays["nll_obs"][idx_arr]
            xp = arrays["xppl"][idx_arr]
            mean_nll_o = float(np.mean(nll_o))
            mean_xp = float(np.mean(xp))
            base_ppl = float(math.exp(min(mean_nll_o, 20.0)))
            bino = float(mean_nll_p / mean_xp) if mean_xp > 1e-9 else None
        else:
            base_ppl = None
            mean_xp = None
            bino = None

        total_t = len(rk)

        # Analytical Fast-DetectGPT conditional curvature z-scores (with token_count < 4 / var <= 1e-9 guards)
        self_curvature_z: Optional[float] = None
        if total_t >= 4 and "mu_perf" in arrays and "var_perf" in arrays:
            mu_p_arr = arrays["mu_perf"][idx_arr]
            var_p_arr = arrays["var_perf"][idx_arr]
            if np.all(np.isfinite(mu_p_arr)) and np.all(np.isfinite(var_p_arr)):
                sum_var_p = float(np.sum(var_p_arr))
                if sum_var_p > 1e-9:
                    diff_p = float(np.sum(-nll_p - mu_p_arr))
                    self_curvature_z = round(diff_p / math.sqrt(sum_var_p), 4)

        fast_detect_z: Optional[float] = None
        if not self.single_model and total_t >= 4 and "var_obs" in arrays:
            var_o_arr = arrays["var_obs"][idx_arr]
            if np.all(np.isfinite(xp)) and np.all(np.isfinite(var_o_arr)):
                sum_var_o = float(np.sum(var_o_arr))
                if sum_var_o > 1e-9:
                    diff_o = float(np.sum(xp - nll_p))
                    fast_detect_z = round(diff_o / math.sqrt(sum_var_o), 4)

        top10_pct = float(np.sum(rk < 10) * 100.0 / total_t)
        r11_100_pct = float(np.sum((rk >= 10) & (rk < 100)) * 100.0 / total_t)
        r101_1000_pct = float(np.sum((rk >= 100) & (rk < 1000)) * 100.0 / total_t)
        r1000p_pct = float(np.sum(rk >= 1000) * 100.0 / total_t)

        # Longest consecutive Top-10 runs within this span
        runs: List[Tuple[int, int, int]] = []  # (run_len, start_idx_pos, end_idx_pos)
        run_start: Optional[int] = None
        for pos, r_val in enumerate(rk):
            if r_val < 10:
                if run_start is None:
                    run_start = pos
            else:
                if run_start is not None:
                    run_len = pos - run_start
                    if run_len >= 6:
                        runs.append((run_len, run_start, pos - 1))
                    run_start = None
        if run_start is not None:
            run_len = len(rk) - run_start
            if run_len >= 6:
                runs.append((run_len, run_start, len(rk) - 1))

        runs.sort(key=lambda x: x[0], reverse=True)
        longest_runs: List[Dict[str, Any]] = []
        for r_len, p_start, p_end in runs[:3]:
            tok_first = idxs[p_start] + 1
            tok_last = idxs[p_end] + 1
            c0 = max(span_start, offsets[tok_first][0])
            c1 = min(span_end, offsets[tok_last][1])
            snippet = text[c0:c1].strip()
            longest_runs.append(
                {
                    "token_length": int(r_len),
                    "text": snippet,
                }
            )

        # Sentence-level burstiness & hot sentences
        sent_nlls: List[float] = []
        sent_ppls: List[float] = []
        sent_details: List[Dict[str, Any]] = []
        if sentences_in_span is None:
            sentences_in_span = split_sentences(text[span_start:span_end], base_offset=span_start)

        for s in sentences_in_span:
            s_idxs = [
                k
                for k in idxs
                if offsets[k + 1][1] > s.start_char and offsets[k + 1][0] < s.end_char
            ]
            if len(s_idxs) < 4:
                continue
            s_arr = np.array(s_idxs, dtype=np.int32)
            s_nll_p = float(np.mean(arrays["nll_perf"][s_arr]))
            s_ppl = float(math.exp(min(s_nll_p, 20.0)))
            s_rk = arrays["ranks"][s_arr]
            s_top10 = float(np.sum(s_rk < 10) * 100.0 / len(s_rk))
            if not self.single_model:
                s_xp = float(np.mean(arrays["xppl"][s_arr]))
                s_bino = float(s_nll_p / s_xp) if s_xp > 1e-9 else None
            else:
                s_bino = None
            sent_nlls.append(s_nll_p)
            sent_ppls.append(s_ppl)
            sent_details.append(
                {
                    "text": s.text,
                    "word_count": count_words(s.text),
                    "token_count": len(s_idxs),
                    "binoculars_score": round(s_bino, 4) if s_bino is not None else None,
                    "ppl": round(s_ppl, 2),
                    "top10_pct": round(s_top10, 2),
                }
            )

        if len(sent_nlls) >= 2:
            sent_nll_std = round(float(np.std(sent_nlls, ddof=0)), 4)
            sent_ppl_std = round(float(np.std(sent_ppls, ddof=0)), 2)
        else:
            sent_nll_std = 0.0
            sent_ppl_std = 0.0

        # Rank hot sentences: lowest binoculars_score (or lowest ppl in single-model mode)
        if not self.single_model:
            sent_details.sort(
                key=lambda d: (
                    d["binoculars_score"] if d["binoculars_score"] is not None else 999.0,
                    d["ppl"],
                )
            )
        else:
            sent_details.sort(key=lambda d: (d["ppl"], -d["top10_pct"]))

        return {
            "word_count": word_count,
            "token_count": total_t,
            "binoculars_score": round(bino, 4) if bino is not None else None,
            "fast_detect_z": fast_detect_z,
            "self_curvature_z": self_curvature_z,
            "ppl": round(ppl, 2),
            "base_ppl": round(base_ppl, 2) if base_ppl is not None else None,
            "log_ppl": round(mean_nll_p, 4),
            "cross_entropy": round(mean_xp, 4) if mean_xp is not None else None,
            "top10_pct": round(top10_pct, 2),
            "rank11_100_pct": round(r11_100_pct, 2),
            "rank101_1000_pct": round(r101_1000_pct, 2),
            "rank1000plus_pct": round(r1000p_pct, 2),
            "sentence_count": len(sentences_in_span),
            "sentence_nll_std": sent_nll_std,
            "sentence_ppl_std": sent_ppl_std,
            "hot_sentences": sent_details[:3],
            "longest_top10_runs": longest_runs,
        }

    def _compute_predictability_risk(self, metrics: Dict[str, Any]) -> float:
        bino = metrics.get("binoculars_score")
        ppl = metrics.get("ppl")
        if ppl is None:
            return 0.0
        top10 = float(metrics.get("top10_pct") or 0.0)
        ppl_std = metrics.get("sentence_ppl_std")
        ppl_std_val = float(ppl_std) if ppl_std is not None else 8.0

        top10_risk = float(np.clip((top10 - 68.0) / (94.0 - 68.0), 0.0, 1.0))
        ppl_risk = float(np.clip((22.0 - float(ppl)) / (22.0 - 4.0), 0.0, 1.0))
        burst_risk = float(np.clip((10.0 - ppl_std_val) / (10.0 - 1.5), 0.0, 1.0))

        if bino is not None:
            bino_risk = float(np.clip((1.02 - float(bino)) / (1.02 - 0.65), 0.0, 1.0))
            pred_risk = (0.42 * ppl_risk + 0.34 * top10_risk + 0.16 * bino_risk + 0.08 * burst_risk) * 100.0
        else:
            pred_risk = (0.48 * ppl_risk + 0.40 * top10_risk + 0.12 * burst_risk) * 100.0
        return round(float(pred_risk), 2)

    def classify_metrics(
        self,
        metrics: Dict[str, Any],
        thresholds: Dict[str, float],
    ) -> Tuple[str, List[str], float]:
        """
        Unified two-axis verdict: Axis 1 (predictability_risk) + Axis 2 (ai_revised_risk).
        Return (verdict, reasons, ai_risk_score [0..100]).
        Verdicts: PASS, REJECT_AI, REJECT_GIBBERISH, SKIP.
        """
        if metrics["token_count"] < 10 or metrics["word_count"] < thresholds["min_words_for_verdict"]:
            return "SKIP", ["Too short for reliable statistical scoring"], 0.0

        reasons: List[str] = []

        # 1. Anti-gibberish gate first (prevents thesaurus salad / broken English gaming)
        rank1k = float(metrics.get("rank1000plus_pct") or 0.0)
        ppl = metrics.get("ppl")
        if rank1k > thresholds["max_rank1000plus_pct"]:
            reasons.append(
                f"rank1000plus_pct={rank1k:.1f}% > {thresholds['max_rank1000plus_pct']:.1f}% ceiling"
            )
        if ppl is not None and ppl > thresholds["max_ppl_gibberish"]:
            reasons.append(
                f"ppl={ppl:.1f} > {thresholds['max_ppl_gibberish']:.1f} gibberish ceiling"
            )
        if reasons:
            return "REJECT_GIBBERISH", reasons, 100.0

        # 2. Compute Axis 1 (predictability_risk) and Axis 2 (ai_revised_risk)
        bino = metrics.get("binoculars_score")
        top10 = float(metrics.get("top10_pct") or 0.0)
        ppl_std = metrics.get("sentence_ppl_std") if metrics.get("sentence_ppl_std") is not None else 8.0

        pred_risk = self._compute_predictability_risk(metrics)
        ai_rev_risk = round(float(metrics.get("ai_revised_risk") or 0.0), 2)
        ai_risk = round(max(pred_risk, ai_rev_risk), 2)

        # 3. Axis 1 hard AI rejection rules (empirically calibrated)
        if bino is not None and bino < thresholds["min_binoculars"]:
            reasons.append(
                f"binoculars_score={bino:.4f} < {thresholds['min_binoculars']:.4f}"
            )
        if ppl is not None and ppl < thresholds["min_ppl_hard"]:
            reasons.append(
                f"ppl={ppl:.2f} < {thresholds['min_ppl_hard']:.1f} floor"
            )
        if top10 > thresholds["hard_max_top10_pct"]:
            reasons.append(
                f"top10_pct={top10:.1f}% > {thresholds['hard_max_top10_pct']:.1f}% ceiling"
            )
        if not reasons and ppl is not None and ppl < thresholds["min_ppl_compound"]:
            if top10 > thresholds["max_top10_compound"]:
                reasons.append(
                    f"low ppl={ppl:.2f} (< {thresholds['min_ppl_compound']:.1f}) with high top10_pct={top10:.1f}% (> {thresholds['max_top10_compound']:.1f}%)"
                )
            elif metrics.get("sentence_count", 0) >= 2 and ppl_std < thresholds["min_sentence_ppl_std"]:
                reasons.append(
                    f"low ppl={ppl:.2f} (< {thresholds['min_ppl_compound']:.1f}) with flat burstiness (sentence_ppl_std={ppl_std:.2f} < {thresholds['min_sentence_ppl_std']:.1f})"
                )

        # 4. Axis 2 AI-revised gate (catches Goodharted high-PPL compressed prose)
        max_ai_rev = float(thresholds.get("max_ai_revised_risk", DEFAULT_THRESHOLDS["max_ai_revised_risk"]))
        if ai_rev_risk >= max_ai_rev:
            reasons.append(
                f"ai_revised_risk={ai_rev_risk:.1f} >= {max_ai_rev:.1f}"
            )

        if reasons:
            return "REJECT_AI", reasons, ai_risk
        return "PASS", [], ai_risk

    def calibrate_from_sample(
        self,
        sample_text: str,
        base_thresholds: Optional[Dict[str, float]] = None,
        base_priors: Optional[Dict[str, float]] = None,
    ) -> Tuple[Dict[str, float], Dict[str, Any]]:
        """Score a user-provided human writing sample and derive bounded calibrated thresholds & priors."""
        thresholds = dict(DEFAULT_THRESHOLDS)
        if base_thresholds:
            thresholds.update(base_thresholds)
        priors = dict(DEFAULT_AI_REVISED_PRIORS)
        if base_priors:
            priors.update(base_priors)

        base_report = self.analyze_text(
            sample_text,
            thresholds=thresholds,
            window_sentences=5,
            window_stride=2,
            priors=priors,
        )
        doc = base_report["document"]
        sample_bino = doc["binoculars_score"]
        sample_top10 = doc["top10_pct"]
        sample_ppl = doc["ppl"]
        sample_purple = doc["rank1000plus_pct"]
        sample_nll_std = doc["sentence_nll_std"]
        sample_ppl_std = doc["sentence_ppl_std"]

        # Shift thresholds conservatively toward the user's real prose baseline
        # while enforcing anti-abuse guardrails so AI-flat or gibberish prose cannot pass.
        if sample_bino is not None:
            cal_bino = min(thresholds["min_binoculars"], sample_bino * 0.88)
            thresholds["min_binoculars"] = round(max(0.76, min(0.90, cal_bino)), 4)

        if sample_ppl is not None:
            cal_hard = min(thresholds["min_ppl_hard"], sample_ppl * 0.78)
            cal_comp = min(thresholds["min_ppl_compound"], sample_ppl * 0.90)
            thresholds["min_ppl_hard"] = round(max(7.5, min(14.0, cal_hard)), 2)
            thresholds["min_ppl_compound"] = round(max(9.0, min(16.0, cal_comp)), 2)
            thresholds["sweet_spot_ppl_max"] = round(max(24.0, min(45.0, sample_ppl * 1.65)), 2)

        if sample_top10 is not None:
            cal_comp_t10 = max(thresholds["max_top10_compound"], sample_top10 + 2.5)
            cal_hard_t10 = max(thresholds["hard_max_top10_pct"], sample_top10 + 5.0)
            thresholds["max_top10_compound"] = round(max(76.0, min(85.0, cal_comp_t10)), 2)
            thresholds["hard_max_top10_pct"] = round(max(80.0, min(88.0, cal_hard_t10)), 2)

        if sample_purple is not None:
            cal_purple = max(thresholds["max_rank1000plus_pct"], sample_purple * 1.45 + 2.0)
            thresholds["max_rank1000plus_pct"] = round(max(9.0, min(15.0, cal_purple)), 2)

        if sample_ppl_std is not None and sample_ppl_std > 0:
            cal_std = min(thresholds["min_sentence_ppl_std"], sample_ppl_std * 0.60)
            thresholds["min_sentence_ppl_std"] = round(max(2.5, min(8.0, cal_std)), 2)

        sample_style = compute_stylometric_stats(sample_text)
        sample_stylo = doc.get("stylometrics") or compute_ai_revised_metrics(sample_text, priors=priors)["stylometrics"]
        calibrated_priors = resolve_ai_revised_priors(priors=priors, sample_style=sample_stylo)

        sample_summary = {
            "word_count": doc["word_count"],
            "token_count": doc["token_count"],
            "binoculars_score": sample_bino,
            "fast_detect_z": doc.get("fast_detect_z"),
            "self_curvature_z": doc.get("self_curvature_z"),
            "ppl": sample_ppl,
            "base_ppl": doc["base_ppl"],
            "top10_pct": sample_top10,
            "rank1000plus_pct": sample_purple,
            "sentence_nll_std": sample_nll_std,
            "sentence_ppl_std": sample_ppl_std,
            "sentence_len_mean": sample_style["sentence_len_mean"],
            "sentence_len_std": sample_style["sentence_len_std"],
            "ttr": sample_style["ttr"],
            "stylometrics": sample_stylo,
            "calibrated_priors": calibrated_priors,
            "ai_revised_risk": doc.get("ai_revised_risk", 0.0),
            "pangram_alignment_risk": doc.get("pangram_alignment_risk", 0.0),
        }
        return thresholds, sample_summary

    def analyze_text(
        self,
        text: str,
        thresholds: Optional[Dict[str, float]] = None,
        window_sentences: int = 5,
        window_stride: int = 2,
        prefix_text: str = "",
        priors: Optional[Dict[str, float]] = None,
        sample_style: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run full document + per-paragraph + Turnitin-style sliding-window scoring.

        When `prefix_text` is provided, the models condition on `prefix_text + text`
        so left-context logprobs match full-document scoring, while all reported
        metrics, paragraphs, windows, and verdicts cover ONLY `text`.
        """
        t0 = time.perf_counter()
        active_thresholds = dict(thresholds or DEFAULT_THRESHOLDS)
        prefix_len = len(prefix_text)
        combined_text = prefix_text + text if prefix_len > 0 else text

        token_ids, offsets = self._tokenize_with_offsets(combined_text)
        score_from_tok = 0
        if prefix_len > 0 and len(offsets) > 1:
            # First target position k (corresponding to token_ids[k + 1]) whose offset overlaps [prefix_len, ...)
            for k in range(len(offsets) - 1):
                if offsets[k + 1][1] > prefix_len:
                    score_from_tok = k
                    break
            else:
                score_from_tok = len(offsets) - 1
        arrays = self._score_tokens(token_ids, score_from_token_idx=score_from_tok)

        raw_paragraphs = split_paragraphs(text)
        paragraphs = [
            SpanRecord(
                index=p.index,
                start_char=p.start_char + prefix_len,
                end_char=p.end_char + prefix_len,
                text=p.text,
                is_prose=p.is_prose,
            )
            for p in raw_paragraphs
        ]
        all_prose_sentences: List[Tuple[int, SpanRecord]] = []  # (paragraph_id, sent)
        para_results: List[Dict[str, Any]] = []

        prev_prose_text: Optional[str] = None
        if prefix_text and prefix_text.strip():
            prefix_prose = [p.text for p in split_paragraphs(prefix_text) if p.is_prose]
            if prefix_prose:
                prev_prose_text = prefix_prose[-1]

        for p in paragraphs:
            if not p.is_prose:
                para_results.append(
                    {
                        "paragraph_id": p.index,
                        "preview": p.text[:90],
                        "is_prose": False,
                        "verdict": "SKIP",
                        "reasons": ["Non-prose markdown heading/delimiter"],
                        "ai_risk_score": 0.0,
                        "predictability_risk": 0.0,
                        "ai_revised_risk": 0.0,
                        "pangram_alignment_risk": 0.0,
                        "stylometrics": _zero_stylometrics(),
                        "sweet_spot_warning": False,
                        "amber_warning": False,
                        "lexical_tells": [],
                        "echo_overlap_with_prev": 0.0,
                        "word_count": count_words(p.text),
                        "token_count": 0,
                        "binoculars_score": None,
                        "fast_detect_z": None,
                        "self_curvature_z": None,
                        "ppl": None,
                        "base_ppl": None,
                        "top10_pct": None,
                        "rank11_100_pct": None,
                        "rank101_1000_pct": None,
                        "rank1000plus_pct": None,
                        "sentence_count": 0,
                        "sentence_nll_std": None,
                        "sentence_ppl_std": None,
                        "hot_sentences": [],
                        "longest_top10_runs": [],
                    }
                )
                continue

            p_sents = split_sentences(p.text, base_offset=p.start_char)
            for s in p_sents:
                all_prose_sentences.append((p.index, s))

            sweet_spot_max = float(active_thresholds.get("sweet_spot_ppl_max", DEFAULT_THRESHOLDS["sweet_spot_ppl_max"]))
            metrics = self._compute_span_metrics(
                text=combined_text,
                token_ids=token_ids,
                offsets=offsets,
                arrays=arrays,
                span_start=p.start_char,
                span_end=p.end_char,
                sentences_in_span=p_sents,
            )
            p_ai_rev = compute_ai_revised_metrics(
                p.text,
                sample_style=sample_style,
                span_metrics=metrics,
                priors=priors,
                sweet_spot_ppl_max=sweet_spot_max,
            )
            metrics["stylometrics"] = p_ai_rev["stylometrics"]
            metrics["ai_revised_risk"] = p_ai_rev["ai_revised_risk"]
            metrics["pangram_alignment_risk"] = p_ai_rev["pangram_alignment_risk"]
            metrics["predictability_risk"] = (
                self._compute_predictability_risk(metrics)
                if (metrics["token_count"] >= 10 and metrics["word_count"] >= active_thresholds["min_words_for_verdict"] and metrics["ppl"] is not None)
                else 0.0
            )
            verdict, reasons, ai_risk = self.classify_metrics(metrics, active_thresholds)
            sweet_spot_warning = bool(
                verdict == "PASS" and metrics["ppl"] is not None and metrics["ppl"] > sweet_spot_max
            )
            amber_thresh = float(active_thresholds.get("amber_ai_revised_risk", 42.0))
            amber_warning = bool(verdict == "PASS" and metrics["ai_revised_risk"] >= amber_thresh)
            lexical_tells = detect_lexical_tells(p.text, prev_prose_text)
            if sweet_spot_warning and "turnitin_overcooked_compression" not in lexical_tells:
                lexical_tells.append("turnitin_overcooked_compression")
            if amber_warning and "pangram_amber_risk" not in lexical_tells:
                lexical_tells.append("pangram_amber_risk")
            if (
                metrics["rank1000plus_pct"] > 2.5
                and (
                    (metrics["ppl"] is not None and metrics["ppl"] > sweet_spot_max)
                    or metrics["stylometrics"]["func_ratio"] < 0.32
                )
                and "turnitin_overcooked_jagged" not in lexical_tells
            ):
                lexical_tells.append("turnitin_overcooked_jagged")
            echo_overlap = compute_echo_overlap(p.text, prev_prose_text)
            prev_prose_text = p.text
            para_results.append(
                {
                    "paragraph_id": p.index,
                    "preview": (p.text[:90] + "...") if len(p.text) > 90 else p.text,
                    "is_prose": True,
                    "verdict": verdict,
                    "reasons": reasons,
                    "ai_risk_score": ai_risk,
                    "sweet_spot_warning": sweet_spot_warning,
                    "amber_warning": amber_warning,
                    "lexical_tells": lexical_tells,
                    "echo_overlap_with_prev": echo_overlap,
                    **metrics,
                }
            )

        # Turnitin-style sliding windows across prose sentences
        window_results: List[Dict[str, Any]] = []
        n_sents = len(all_prose_sentences)
        if n_sents > 0:
            w_size = max(1, min(window_sentences, n_sents))
            stride = max(1, window_stride)
            starts = list(range(0, max(1, n_sents - w_size + 1), stride))
            if starts[-1] + w_size < n_sents:
                starts.append(n_sents - w_size)

            for w_idx, s_i in enumerate(starts, start=1):
                w_slice = all_prose_sentences[s_i : s_i + w_size]
                w_sents = [item[1] for item in w_slice]
                w_para_ids = sorted(set(item[0] for item in w_slice))
                w_start_char = w_sents[0].start_char
                w_end_char = w_sents[-1].end_char
                w_metrics = self._compute_span_metrics(
                    text=combined_text,
                    token_ids=token_ids,
                    offsets=offsets,
                    arrays=arrays,
                    span_start=w_start_char,
                    span_end=w_end_char,
                    sentences_in_span=w_sents,
                )
                w_text = combined_text[w_start_char:w_end_char]
                w_sweet_max = float(active_thresholds.get("sweet_spot_ppl_max", DEFAULT_THRESHOLDS["sweet_spot_ppl_max"]))
                w_ai_rev = compute_ai_revised_metrics(
                    w_text,
                    sample_style=sample_style,
                    span_metrics=w_metrics,
                    priors=priors,
                    sweet_spot_ppl_max=w_sweet_max,
                )
                w_metrics["stylometrics"] = w_ai_rev["stylometrics"]
                w_metrics["ai_revised_risk"] = w_ai_rev["ai_revised_risk"]
                w_metrics["pangram_alignment_risk"] = w_ai_rev["pangram_alignment_risk"]
                w_metrics["predictability_risk"] = (
                    self._compute_predictability_risk(w_metrics)
                    if (w_metrics["token_count"] >= 10 and w_metrics["word_count"] >= active_thresholds["min_words_for_verdict"] and w_metrics["ppl"] is not None)
                    else 0.0
                )
                w_verdict, w_reasons, w_risk = self.classify_metrics(w_metrics, active_thresholds)
                window_results.append(
                    {
                        "window_id": w_idx,
                        "sentence_range": [s_i + 1, s_i + len(w_sents)],
                        "char_range": [w_start_char - prefix_len, w_end_char - prefix_len],
                        "paragraph_ids": w_para_ids,
                        "verdict": w_verdict,
                        "reasons": w_reasons,
                        "ai_risk_score": w_risk,
                        **w_metrics,
                    }
                )

        # Whole-target metrics (strictly excludes prefix_text)
        sweet_spot_max = float(active_thresholds.get("sweet_spot_ppl_max", DEFAULT_THRESHOLDS["sweet_spot_ppl_max"]))
        doc_metrics = self._compute_span_metrics(
            text=combined_text,
            token_ids=token_ids,
            offsets=offsets,
            arrays=arrays,
            span_start=prefix_len,
            span_end=len(combined_text),
            sentences_in_span=[item[1] for item in all_prose_sentences],
        )
        doc_ai_rev = compute_ai_revised_metrics(
            text,
            sample_style=sample_style,
            span_metrics=doc_metrics,
            priors=priors,
            sweet_spot_ppl_max=sweet_spot_max,
        )
        doc_metrics["stylometrics"] = doc_ai_rev["stylometrics"]
        doc_metrics["ai_revised_risk"] = doc_ai_rev["ai_revised_risk"]
        doc_metrics["pangram_alignment_risk"] = doc_ai_rev["pangram_alignment_risk"]
        doc_metrics["predictability_risk"] = (
            self._compute_predictability_risk(doc_metrics)
            if (doc_metrics["token_count"] >= 10 and doc_metrics["word_count"] >= active_thresholds["min_words_for_verdict"] and doc_metrics["ppl"] is not None)
            else 0.0
        )
        doc_verdict, doc_reasons, doc_risk = self.classify_metrics(doc_metrics, active_thresholds)
        doc_sweet_spot_warning = bool(
            doc_verdict == "PASS" and doc_metrics["ppl"] is not None and doc_metrics["ppl"] > sweet_spot_max
        )

        # Overall verdict (strict hard gate: ANY flagged paragraph fails the document)
        flagged_gibberish = [p["paragraph_id"] for p in para_results if p["verdict"] == "REJECT_GIBBERISH"]
        flagged_ai = [p["paragraph_id"] for p in para_results if p["verdict"] == "REJECT_AI"]
        flagged_windows = [w["window_id"] for w in window_results if w["verdict"] in ("REJECT_AI", "REJECT_GIBBERISH")]

        if flagged_gibberish or doc_verdict == "REJECT_GIBBERISH":
            overall_verdict = "REJECT_GIBBERISH"
        elif flagged_ai or doc_verdict == "REJECT_AI":
            overall_verdict = "REJECT_AI"
        elif doc_verdict == "SKIP":
            overall_verdict = "SKIP"
        else:
            overall_verdict = "PASS"

        elapsed = round(time.perf_counter() - t0, 3)

        # Compute worst binoculars across scored prose paragraphs
        scored_binos = [
            p["binoculars_score"]
            for p in para_results
            if p["is_prose"] and p["binoculars_score"] is not None and p["verdict"] != "SKIP"
        ]
        worst_bino = min(scored_binos) if scored_binos else doc_metrics["binoculars_score"]

        return {
            "models": {
                "preset": self.preset,
                "performer": self.performer_model_id,
                "observer": self.observer_model_id,
                "mode": "single_model" if self.single_model else "binoculars_dual",
            },
            "timing_seconds": {
                "model_load": self.load_seconds,
                "scoring": elapsed,
            },
            "thresholds": active_thresholds,
            "overall_verdict": overall_verdict,
            "needs_rewrite": overall_verdict in ("REJECT_AI", "REJECT_GIBBERISH"),
            "hot_paragraphs": sorted(set(flagged_ai + flagged_gibberish)),
            "flagged_ai_paragraphs": flagged_ai,
            "flagged_gibberish_paragraphs": flagged_gibberish,
            "flagged_windows": flagged_windows,
            "worst_binoculars_score": worst_bino,
            "document": {
                "verdict": doc_verdict,
                "reasons": doc_reasons,
                "ai_risk_score": doc_risk,
                "sweet_spot_warning": doc_sweet_spot_warning,
                **doc_metrics,
            },
            "paragraphs": para_results,
            "sliding_windows": window_results,
        }


class SequenceClassifierEngine:
    """Heterogeneous RoBERTa/DeBERTa/Desklib sequence-classification AI detector (independent of MLX Qwen).

    Supports single models, custom DesklibAIDetectionModel (mean-pooling + 1-logit sigmoid head),
    and comma-separated multi-model ensembles averaged by probability.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_CLASSIFIER_MODEL,
        threshold: float = DEFAULT_CLASSIFIER_THRESHOLD,
        max_length: int = 510,
        chunk_stride: int = 256,
    ) -> None:
        self.model_ids = [m.strip() for m in str(model_id).split(",") if m.strip()]
        if not self.model_ids:
            raise ValueError("classifier model_id cannot be empty")
        self.model_id = ",".join(self.model_ids)
        self.threshold = float(threshold)
        self.max_length = max_length
        self.chunk_stride = chunk_stride

        t0 = time.perf_counter()
        try:
            import torch
            import torch.nn as nn
            from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Cross-check classifier requires `torch` and `transformers`. "
                "Install with: uv pip install torch (or pip install torch)."
            ) from exc

        self.torch = torch
        if torch.backends.mps.is_available():
            self.device = "mps"
        elif torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"

        class _DesklibAIDetectionModel(nn.Module):
            def __init__(self_m, config: Any) -> None:
                super().__init__()
                self_m.model = AutoModel.from_config(config)
                self_m.classifier = nn.Linear(config.hidden_size, 1)

            def forward(self_m, input_ids: Any, attention_mask: Any) -> Any:
                outputs = self_m.model(input_ids=input_ids, attention_mask=attention_mask)
                lhs = outputs.last_hidden_state
                mask = attention_mask.unsqueeze(-1).expand(lhs.size()).float()
                pooled = torch.sum(lhs * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)
                return self_m.classifier(pooled)

        self._models: List[Dict[str, Any]] = []
        with contextlib.redirect_stdout(sys.stderr):
            from transformers.utils import cached_file
            from transformers.utils import logging as hf_logging
            hf_logging.set_verbosity_error()

            for mid in self.model_ids:
                cfg = AutoConfig.from_pretrained(mid)
                tok = AutoTokenizer.from_pretrained(mid)
                archs = getattr(cfg, "architectures", None) or []
                if "DesklibAIDetectionModel" in archs:
                    from safetensors.torch import load_file as safetensors_load_file
                    model = _DesklibAIDetectionModel(cfg)
                    local_sf = Path(mid) / "model.safetensors"
                    sf_path = str(local_sf) if local_sf.exists() else cached_file(mid, "model.safetensors")
                    state_dict = safetensors_load_file(sf_path)
                    model.load_state_dict(state_dict, strict=True)
                    ai_idx = 0
                else:
                    model = AutoModelForSequenceClassification.from_pretrained(mid)
                    id2label = getattr(model.config, "id2label", None) or {}
                    ai_idx = 1
                    for k, v in id2label.items():
                        label_low = str(v).lower()
                        if any(tok_w in label_low for tok_w in ("ai", "fake", "gpt", "chatgpt", "machine", "generated", "llm")):
                            ai_idx = int(k)
                            break
                model.to(self.device).eval()
                self._models.append(
                    {
                        "model_id": mid,
                        "tokenizer": tok,
                        "model": model,
                        "ai_label_idx": ai_idx,
                    }
                )

        # Backwards-compatible aliases pointing to first model
        self.tokenizer = self._models[0]["tokenizer"]
        self.model = self._models[0]["model"]
        self.ai_label_idx = self._models[0]["ai_label_idx"]
        self.load_seconds = round(time.perf_counter() - t0, 3)

    def _score_single_model(self, entry: Dict[str, Any], stripped: str) -> float:
        torch = self.torch
        tok = entry["tokenizer"]
        model = entry["model"]
        ai_idx = entry["ai_label_idx"]
        enc_ids = tok.encode(stripped, add_special_tokens=False)
        body_limit = max(64, self.max_length - 2)
        if len(enc_ids) <= body_limit:
            chunks = [enc_ids]
        else:
            step = max(32, min(self.chunk_stride, body_limit))
            chunks = []
            pos = 0
            while pos < len(enc_ids):
                chunks.append(enc_ids[pos : pos + body_limit])
                if pos + body_limit >= len(enc_ids):
                    break
                pos += step

        probs: List[float] = []
        bos = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
        eos = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
        with torch.no_grad():
            for chunk in chunks:
                seq = ([bos] if bos is not None else []) + chunk + ([eos] if eos is not None else [])
                inp = torch.tensor([seq], dtype=torch.long, device=self.device)
                attn = torch.ones_like(inp)
                out = model(input_ids=inp, attention_mask=attn)
                logits = out.logits if hasattr(out, "logits") else out
                if logits.shape[-1] == 1:
                    p_ai = float(torch.sigmoid(logits[0, 0]).cpu().item())
                else:
                    p_ai = float(torch.softmax(logits, dim=-1)[0, ai_idx].cpu().item())
                probs.append(p_ai)
        return round(float(np.mean(probs)), 4)

    def score_text_breakdown(self, text: str) -> Tuple[float, Dict[str, float]]:
        """Return (mean P(AI), {model_id: P(AI)}) across all loaded classifier models."""
        stripped = text.strip()
        if not stripped:
            return 0.0, {m["model_id"]: 0.0 for m in self._models}
        per_model: Dict[str, float] = {}
        for m in self._models:
            per_model[m["model_id"]] = self._score_single_model(m, stripped)
        avg_prob = round(float(np.mean(list(per_model.values()))), 4)
        return avg_prob, per_model

    def score_text_ai_prob(self, text: str) -> float:
        """Return P(AI) in [0, 1], averaged across comma-separated models when applicable."""
        avg_prob, _ = self.score_text_breakdown(text)
        return avg_prob

    def evaluate_document(
        self,
        text: str,
        mlx_overall_verdict: str,
        min_words: int = 15,
        sample_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run document + per-paragraph classification, sample FPR sanity guard, and compare against MLX verdict."""
        t0 = time.perf_counter()
        paras = split_paragraphs(text)
        para_out: List[Dict[str, Any]] = []
        flagged_paras: List[int] = []

        for p in paras:
            wc = count_words(p.text)
            if not p.is_prose or wc < min_words:
                para_out.append(
                    {
                        "paragraph_id": p.index,
                        "ai_prob": None,
                        "per_model": None,
                        "verdict": "SKIP",
                    }
                )
                continue
            p_ai, p_per_model = self.score_text_breakdown(p.text)
            v = "REJECT_AI" if p_ai >= self.threshold else "PASS"
            if v == "REJECT_AI":
                flagged_paras.append(p.index)
            para_out.append(
                {
                    "paragraph_id": p.index,
                    "ai_prob": p_ai,
                    "per_model": p_per_model,
                    "verdict": v,
                }
            )

        doc_prob, per_model_doc = self.score_text_breakdown(text)
        doc_verdict = "REJECT_AI" if (doc_prob >= self.threshold or bool(flagged_paras)) else "PASS"
        agreement = _cross_check_agreement(mlx_overall_verdict, doc_verdict)

        sample_ai_prob: Optional[float] = None
        per_model_sample: Optional[Dict[str, float]] = None
        sample_fpr_warning = False
        if sample_text is not None and sample_text.strip():
            sample_ai_prob, per_model_sample = self.score_text_breakdown(sample_text)
            sample_fpr_warning = bool(sample_ai_prob >= self.threshold)
        cross_check_trusted = not sample_fpr_warning
        effective_agreement = _effective_cross_check_agreement(agreement, sample_fpr_warning)

        return {
            "classifier_model": self.model_id,
            "device": self.device,
            "threshold": self.threshold,
            "load_seconds": self.load_seconds,
            "scoring_seconds": round(time.perf_counter() - t0, 3),
            "document_ai_prob": doc_prob,
            "per_model_document": per_model_doc,
            "classifier_verdict": doc_verdict,
            "flagged_paragraphs": flagged_paras,
            "paragraphs": para_out,
            "agreement": agreement,
            "effective_agreement": effective_agreement,
            "sample_ai_prob": sample_ai_prob,
            "sample_fpr_warning": sample_fpr_warning,
            "per_model_sample": per_model_sample,
            "cross_check_trusted": cross_check_trusted,
        }


RoBERTaClassifierEngine = SequenceClassifierEngine


def load_pangram_api_key(env_path: Optional[Path] = None) -> str:
    """Load PANGRAM_API_KEY from environment or ~/.config/gan-humanizer/.env."""
    env_key = os.environ.get("PANGRAM_API_KEY", "").strip()
    if env_key:
        return env_key

    dotenv_file = env_path if env_path is not None else DEFAULT_PANGRAM_ENV_PATH
    if dotenv_file.is_file():
        for raw_line in dotenv_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "PANGRAM_API_KEY":
                val = v.strip()
                if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
                    val = val[1:-1].strip()
                if val:
                    return val

    raise RuntimeError(
        "--pangram requires PANGRAM_API_KEY in environment or ~/.config/gan-humanizer/.env"
    )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json_atomic(target_path: Path, payload: Dict[str, Any]) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _resolve_pangram_cache_dir(cache_dir: Optional[Path]) -> Optional[Path]:
    if cache_dir is None:
        return None
    if cache_dir == DEFAULT_PANGRAM_CACHE_DIR:
        env_dir = os.environ.get("GAN_HUMANIZER_PANGRAM_CACHE_DIR", "").strip()
        if env_dir:
            return Path(env_dir)
    return Path(cache_dir)


def _resolve_pangram_log_path(log_path: Optional[Path]) -> Optional[Path]:
    if log_path is None:
        return None
    if log_path == DEFAULT_PANGRAM_LOG_PATH:
        env_log = os.environ.get("GAN_HUMANIZER_PANGRAM_LOG", "").strip()
        if env_log:
            return Path(env_log)
    return Path(log_path)


def compute_pangram_cache_key(text: str, model: str = "default") -> Tuple[str, str]:
    """Return (text_sha256, cache_key) for deterministic Pangram response caching."""
    text_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
    cache_key = hashlib.sha256(f"{model}\n{text}".encode("utf-8")).hexdigest()
    return text_sha256, cache_key


def _read_pangram_cache(
    cache_dir: Path,
    cache_key: str,
    text_sha256: str,
    model: str,
) -> Optional[Dict[str, Any]]:
    cache_file = cache_dir / f"{cache_key}.json"
    if not cache_file.is_file():
        return None
    try:
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if (
        payload.get("cache_key") != cache_key
        or payload.get("text_sha256") != text_sha256
        or payload.get("model") != model
    ):
        return None
    resp = payload.get("response")
    if not isinstance(resp, dict) or not all(k in resp for k in PANGRAM_RESPONSE_KEYS):
        return None
    return {k: resp[k] for k in PANGRAM_RESPONSE_KEYS}


def _write_pangram_cache(
    cache_dir: Path,
    cache_key: str,
    text_sha256: str,
    model: str,
    response: Dict[str, Any],
) -> None:
    payload = {
        "cache_key": cache_key,
        "text_sha256": text_sha256,
        "model": model,
        "cached_at_utc": _utc_now_iso(),
        "response": {k: response.get(k) for k in PANGRAM_RESPONSE_KEYS},
    }
    _write_json_atomic(cache_dir / f"{cache_key}.json", payload)


def append_pangram_audit_log(
    log_path: Optional[Path],
    *,
    event: str,
    mode: str,
    model: str,
    text_sha256: str,
    word_count: int,
    char_count: int,
    cache_hit: bool,
    live_call_made: bool,
    budget_used: Optional[int],
    budget_limit: Optional[int],
) -> None:
    """Append a strictly privacy-safe JSONL metadata entry (no raw text, windows, or API keys)."""
    resolved_log = _resolve_pangram_log_path(log_path)
    if resolved_log is None:
        return
    entry = {
        "timestamp_utc": _utc_now_iso(),
        "event": event,
        "mode": mode,
        "model": model,
        "text_sha256": text_sha256,
        "word_count": int(word_count),
        "char_count": int(char_count),
        "cache_hit": bool(cache_hit),
        "live_call_made": bool(live_call_made),
        "budget_used": budget_used,
        "budget_limit": budget_limit,
    }
    resolved_log.parent.mkdir(parents=True, exist_ok=True)
    with open(resolved_log, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


class PangramBudgetTracker:
    """Hard-cap live Pangram API call counter with atomic, lock-safe JSON persistence."""

    def __init__(
        self,
        max_calls: Optional[int] = DEFAULT_PANGRAM_BUDGET,
        budget_file: Optional[Path] = None,
    ) -> None:
        if max_calls is not None and int(max_calls) < 0:
            raise ValueError("max_calls must be >= 0")
        self.max_calls: Optional[int] = int(max_calls) if max_calls is not None else None
        self.budget_file: Optional[Path] = Path(budget_file) if budget_file is not None else None
        self._thread_lock = threading.Lock()
        self.live_calls_used: int = 0

        if self.budget_file is not None and self.budget_file.exists():
            with self._locked():
                self.live_calls_used = self._read_budget_file()

    @contextlib.contextmanager
    def _locked(self):
        with self._thread_lock:
            if self.budget_file is None:
                yield
                return
            self.budget_file.parent.mkdir(parents=True, exist_ok=True)
            lock_path = Path(f"{self.budget_file}.lock")
            with open(lock_path, "a+", encoding="utf-8") as lock_handle:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

    def _read_budget_file(self) -> int:
        assert self.budget_file is not None
        try:
            raw = json.loads(self.budget_file.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Corrupt Pangram budget file {self.budget_file}: {exc}") from exc
        if not isinstance(raw, dict):
            raise RuntimeError(f"Corrupt Pangram budget file {self.budget_file}: expected JSON object")
        used = raw.get("live_calls_used")
        if isinstance(used, bool) or not isinstance(used, int) or used < 0:
            raise RuntimeError(
                f"Corrupt Pangram budget file {self.budget_file}: invalid live_calls_used={used!r}"
            )
        return used

    def _sync_from_disk_locked(self) -> None:
        if self.budget_file is not None and self.budget_file.exists():
            self.live_calls_used = self._read_budget_file()

    @property
    def remaining(self) -> Optional[int]:
        if self.max_calls is None:
            return None
        with self._locked():
            self._sync_from_disk_locked()
            return max(0, self.max_calls - self.live_calls_used)

    def can_spend(self) -> bool:
        if self.max_calls is None:
            return True
        with self._locked():
            self._sync_from_disk_locked()
            return self.live_calls_used < self.max_calls

    def _persist(self) -> None:
        if self.budget_file is None:
            return
        _write_json_atomic(
            self.budget_file,
            {
                "live_calls_used": self.live_calls_used,
                "updated_at_utc": _utc_now_iso(),
            },
        )

    def acquire_slot(self) -> int:
        with self._locked():
            self._sync_from_disk_locked()
            if self.max_calls is not None and self.live_calls_used >= self.max_calls:
                raise PangramBudgetExceededError(
                    f"Pangram live API call budget exhausted ({self.live_calls_used}/{self.max_calls})"
                )
            self.live_calls_used += 1
            self._persist()
            return self.live_calls_used


def run_pangram_check(
    text: str,
    model: str = "default",
    *,
    api_key: Optional[str] = None,
    env_path: Optional[Path] = None,
    poll_interval: float = 1.0,
    timeout_seconds: float = 120.0,
    cache_dir: Optional[Path] = None,
    use_cache: bool = False,
    budget_tracker: Optional[PangramBudgetTracker] = None,
    log_path: Optional[Path] = None,
    mode: str = "full",
) -> Dict[str, Any]:
    """Submit text to Pangram v3 external API (opt-in only) and poll until completion."""
    text_sha256, cache_key = compute_pangram_cache_key(text, model=model)
    resolved_cache_dir = _resolve_pangram_cache_dir(cache_dir) if use_cache else None
    wc = count_words(text)
    cc = len(text)

    if resolved_cache_dir is not None:
        cached_resp = _read_pangram_cache(resolved_cache_dir, cache_key, text_sha256, model)
        if cached_resp is not None:
            if log_path is not None:
                append_pangram_audit_log(
                    log_path,
                    event="cache_hit",
                    mode=mode,
                    model=model,
                    text_sha256=text_sha256,
                    word_count=wc,
                    char_count=cc,
                    cache_hit=True,
                    live_call_made=False,
                    budget_used=budget_tracker.live_calls_used if budget_tracker else None,
                    budget_limit=budget_tracker.max_calls if budget_tracker else None,
                )
            return cached_resp

    if budget_tracker is not None and not budget_tracker.can_spend():
        if log_path is not None:
            append_pangram_audit_log(
                log_path,
                event="budget_blocked",
                mode=mode,
                model=model,
                text_sha256=text_sha256,
                word_count=wc,
                char_count=cc,
                cache_hit=False,
                live_call_made=False,
                budget_used=budget_tracker.live_calls_used,
                budget_limit=budget_tracker.max_calls,
            )
        raise PangramBudgetExceededError(
            f"Pangram live API call budget exhausted ({budget_tracker.live_calls_used}/{budget_tracker.max_calls})"
        )

    resolved_key = api_key.strip() if api_key else load_pangram_api_key(env_path=env_path)
    if not resolved_key:
        raise RuntimeError(
            "--pangram requires PANGRAM_API_KEY in environment or ~/.config/gan-humanizer/.env"
        )

    payload = json.dumps(
        {
            "text": text,
            "model": model,
            "public_dashboard_link": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        PANGRAM_TASK_ENDPOINT,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "x-api-key": resolved_key,
        },
        method="POST",
    )

    if budget_tracker is not None:
        try:
            budget_tracker.acquire_slot()
        except PangramBudgetExceededError:
            if log_path is not None:
                append_pangram_audit_log(
                    log_path,
                    event="budget_blocked",
                    mode=mode,
                    model=model,
                    text_sha256=text_sha256,
                    word_count=wc,
                    char_count=cc,
                    cache_hit=False,
                    live_call_made=False,
                    budget_used=budget_tracker.live_calls_used,
                    budget_limit=budget_tracker.max_calls,
                )
            raise

    try:
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                submit_data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Pangram submit failed with HTTP {exc.code}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Pangram submit failed: {exc.reason}") from exc

        stage = submit_data.get("stage")
        poll_data = submit_data
        task_id = submit_data.get("task_id") or submit_data.get("id")

        if stage != "STAGE_SUCCESS":
            if not task_id:
                raise RuntimeError(f"Pangram task submission did not return task_id (stage={stage})")
            deadline = time.monotonic() + float(timeout_seconds)
            task_url = f"{PANGRAM_TASK_ENDPOINT}/{task_id}"
            while True:
                if stage == "STAGE_FAILED":
                    err_msg = poll_data.get("error") or poll_data.get("message") or "STAGE_FAILED"
                    raise RuntimeError(f"Pangram task {task_id} failed: {err_msg}")
                if stage == "STAGE_SUCCESS":
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Pangram task {task_id} timed out after {timeout_seconds:.1f}s")
                if poll_interval > 0:
                    time.sleep(poll_interval)
                poll_req = urllib.request.Request(
                    task_url,
                    headers={"x-api-key": resolved_key},
                    method="GET",
                )
                try:
                    with urllib.request.urlopen(poll_req, timeout=30) as resp:
                        poll_data = json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as exc:
                    raise RuntimeError(f"Pangram poll failed with HTTP {exc.code}") from exc
                except urllib.error.URLError as exc:
                    raise RuntimeError(f"Pangram poll failed: {exc.reason}") from exc
                stage = poll_data.get("stage")

        res = poll_data.get("result") if isinstance(poll_data.get("result"), dict) else poll_data
        out = {
            "headline": res.get("headline", poll_data.get("headline")),
            "prediction": res.get("prediction", poll_data.get("prediction")),
            "fraction_ai": res.get("fraction_ai", poll_data.get("fraction_ai")),
            "fraction_ai_assisted": res.get("fraction_ai_assisted", poll_data.get("fraction_ai_assisted")),
            "fraction_human": res.get("fraction_human", poll_data.get("fraction_human")),
            "windows": res.get("windows", poll_data.get("windows", [])),
            "version": res.get("version", poll_data.get("version", model)),
        }
    except Exception:
        if log_path is not None:
            append_pangram_audit_log(
                log_path,
                event="error",
                mode=mode,
                model=model,
                text_sha256=text_sha256,
                word_count=wc,
                char_count=cc,
                cache_hit=False,
                live_call_made=True,
                budget_used=budget_tracker.live_calls_used if budget_tracker else None,
                budget_limit=budget_tracker.max_calls if budget_tracker else None,
            )
        raise

    if resolved_cache_dir is not None:
        try:
            _write_pangram_cache(resolved_cache_dir, cache_key, text_sha256, model, out)
        except OSError as exc:
            print(f"Warning: failed to write Pangram cache ({resolved_cache_dir}): {exc}", file=sys.stderr)
    if log_path is not None:
        append_pangram_audit_log(
            log_path,
            event="live_call",
            mode=mode,
            model=model,
            text_sha256=text_sha256,
            word_count=wc,
            char_count=cc,
            cache_hit=False,
            live_call_made=True,
            budget_used=budget_tracker.live_calls_used if budget_tracker else None,
            budget_limit=budget_tracker.max_calls if budget_tracker else None,
        )
    return out


_REAL_RUN_PANGRAM_CHECK = run_pangram_check


def execute_pangram_request(
    text: str,
    model: str = "default",
    *,
    cache_dir: Optional[Path] = DEFAULT_PANGRAM_CACHE_DIR,
    use_cache: bool = True,
    budget_tracker: Optional[PangramBudgetTracker] = None,
    log_path: Optional[Path] = DEFAULT_PANGRAM_LOG_PATH,
    mode: str = "full",
    runner: Optional[Any] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Execute a cache-first, budget-capped, audit-logged Pangram check."""
    text_sha256, cache_key = compute_pangram_cache_key(text, model=model)
    resolved_cache_dir = _resolve_pangram_cache_dir(cache_dir) if use_cache else None
    wc = count_words(text)
    cc = len(text)

    if resolved_cache_dir is not None:
        cached_resp = _read_pangram_cache(resolved_cache_dir, cache_key, text_sha256, model)
        if cached_resp is not None:
            append_pangram_audit_log(
                log_path,
                event="cache_hit",
                mode=mode,
                model=model,
                text_sha256=text_sha256,
                word_count=wc,
                char_count=cc,
                cache_hit=True,
                live_call_made=False,
                budget_used=budget_tracker.live_calls_used if budget_tracker else None,
                budget_limit=budget_tracker.max_calls if budget_tracker else None,
            )
            return cached_resp, {
                "cached": True,
                "live_call_made": False,
                "text_sha256": text_sha256,
                "cache_key": cache_key,
                "budget_used": budget_tracker.live_calls_used if budget_tracker else None,
                "budget_limit": budget_tracker.max_calls if budget_tracker else None,
            }

    if budget_tracker is not None and not budget_tracker.can_spend():
        append_pangram_audit_log(
            log_path,
            event="budget_blocked",
            mode=mode,
            model=model,
            text_sha256=text_sha256,
            word_count=wc,
            char_count=cc,
            cache_hit=False,
            live_call_made=False,
            budget_used=budget_tracker.live_calls_used,
            budget_limit=budget_tracker.max_calls,
        )
        raise PangramBudgetExceededError(
            f"Pangram live API call budget exhausted ({budget_tracker.live_calls_used}/{budget_tracker.max_calls})"
        )

    call_fn = runner if runner is not None else run_pangram_check
    if call_fn is _REAL_RUN_PANGRAM_CHECK:
        load_pangram_api_key()

    if budget_tracker is not None:
        try:
            budget_tracker.acquire_slot()
        except PangramBudgetExceededError:
            append_pangram_audit_log(
                log_path,
                event="budget_blocked",
                mode=mode,
                model=model,
                text_sha256=text_sha256,
                word_count=wc,
                char_count=cc,
                cache_hit=False,
                live_call_made=False,
                budget_used=budget_tracker.live_calls_used,
                budget_limit=budget_tracker.max_calls,
            )
            raise

    try:
        out = call_fn(text, model=model)
    except Exception:
        append_pangram_audit_log(
            log_path,
            event="error",
            mode=mode,
            model=model,
            text_sha256=text_sha256,
            word_count=wc,
            char_count=cc,
            cache_hit=False,
            live_call_made=True,
            budget_used=budget_tracker.live_calls_used if budget_tracker else None,
            budget_limit=budget_tracker.max_calls if budget_tracker else None,
        )
        raise

    cache_write_error: Optional[str] = None
    if resolved_cache_dir is not None:
        try:
            _write_pangram_cache(resolved_cache_dir, cache_key, text_sha256, model, out)
        except OSError as exc:
            cache_write_error = str(exc)
            print(f"Warning: failed to write Pangram cache ({resolved_cache_dir}): {exc}", file=sys.stderr)

    append_pangram_audit_log(
        log_path,
        event="live_call",
        mode=mode,
        model=model,
        text_sha256=text_sha256,
        word_count=wc,
        char_count=cc,
        cache_hit=False,
        live_call_made=True,
        budget_used=budget_tracker.live_calls_used if budget_tracker else None,
        budget_limit=budget_tracker.max_calls if budget_tracker else None,
    )
    meta: Dict[str, Any] = {
        "cached": False,
        "live_call_made": True,
        "text_sha256": text_sha256,
        "cache_key": cache_key,
        "budget_used": budget_tracker.live_calls_used if budget_tracker else None,
        "budget_limit": budget_tracker.max_calls if budget_tracker else None,
    }
    if cache_write_error is not None:
        meta["cache_write_error"] = cache_write_error
    return out, meta


def _classifier_verdict(ai_prob: float, threshold: float = DEFAULT_CLASSIFIER_THRESHOLD) -> str:
    return "REJECT_AI" if float(ai_prob) >= float(threshold) else "PASS"


def _cross_check_agreement(mlx_verdict: str, classifier_verdict: str) -> str:
    mlx_pass = mlx_verdict == "PASS"
    cls_pass = classifier_verdict == "PASS"
    if mlx_pass and cls_pass:
        return "both_pass"
    if mlx_pass and not cls_pass:
        return "mlx_only_pass"
    if not mlx_pass and cls_pass:
        return "classifier_only_pass"
    return "both_reject"


def _effective_cross_check_agreement(raw_agreement: str, sample_fpr_warning: bool) -> str:
    if sample_fpr_warning and raw_agreement == "mlx_only_pass":
        return "both_pass_trusted"
    return raw_agreement


def _compute_candidate_cooled(
    *,
    orig_verdict: str,
    cand_verdict: str,
    d_risk: float,
    d_ppl: Optional[float],
    d_top10: float,
    d_bino: Optional[float],
    orig_cls_verdict: Optional[str] = None,
    cand_cls_verdict: Optional[str] = None,
    d_cls_prob: Optional[float] = None,
    sample_fpr_warning: bool = False,
) -> bool:
    """Return True if candidate measurably cooled relative to original without regressing."""
    verdict_improved = (
        (cand_verdict == "PASS" and orig_verdict != "PASS")
        or (cand_verdict == "REJECT_AI" and orig_verdict == "REJECT_GIBBERISH")
    )
    verdict_regressed = orig_verdict == "PASS" and cand_verdict != "PASS"
    mlx_cooled = (
        cand_verdict != "REJECT_GIBBERISH"
        and not verdict_regressed
        and (
            verdict_improved
            or (
                d_risk <= 0.0
                and (
                    d_risk < -2.0
                    or (d_ppl is not None and d_ppl > 3.0 and d_top10 < -1.5)
                    or (d_bino is not None and d_bino > 0.03)
                )
            )
        )
    )
    if sample_fpr_warning:
        # Domain-inverted classifier flagged the user's own human sample: disable classifier regression veto
        return mlx_cooled
    if orig_cls_verdict is not None and cand_cls_verdict is not None and d_cls_prob is not None:
        cls_regressed = orig_verdict != "REJECT_GIBBERISH" and (
            (orig_cls_verdict == "PASS" and cand_cls_verdict != "PASS")
            or (cand_cls_verdict != "PASS" and d_cls_prob > 0.05)
        )
        cls_flipped_pass = orig_cls_verdict == "REJECT_AI" and cand_cls_verdict == "PASS"
        cls_cooled = (
            cand_verdict != "REJECT_GIBBERISH"
            and not verdict_regressed
            and ((cand_verdict == "PASS" and d_risk <= 5.0) or d_risk <= 0.0)
            and (d_cls_prob <= -0.10 or cls_flipped_pass)
        )
        return (not cls_regressed) and (mlx_cooled or cls_cooled)
    return mlx_cooled


def _select_recommended_candidate(
    ranking: Sequence[Dict[str, Any]],
) -> Tuple[Optional[str], Optional[str], bool]:
    """Return (recommended_candidate, recommended_verdict, cooled) enforcing the strict non-cooling invariant."""
    best = ranking[0] if ranking else None
    has_cooled_winner = (
        best is not None
        and best["overall_verdict"] != "REJECT_GIBBERISH"
        and bool(best.get("cooled"))
    )
    if not has_cooled_winner or best is None:
        return None, None, False
    return best["path"], best["overall_verdict"], True


def read_input_text(path_str: str) -> str:
    if path_str == "-":
        return sys.stdin.read()
    p = Path(path_str)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {path_str}")
    return p.read_text(encoding="utf-8")


def _compute_entry_style_penalty(
    doc: Dict[str, Any],
    sample_style: Optional[Dict[str, Any]],
) -> float:
    if not sample_style:
        return 0.0
    d_stylo = doc.get("stylometrics")
    if not isinstance(d_stylo, dict):
        return 0.0
    s_stylo = sample_style.get("stylometrics", sample_style)
    if not isinstance(s_stylo, dict):
        return 0.0
    scales = (
        ("func_ratio", 0.16),
        ("aux_ratio", 0.045),
        ("mean_word_len", 0.90),
        ("consec_long_ratio", 0.12),
        ("pron_opener_rate", 0.16),
    )
    diffs: List[float] = []
    for key, scale in scales:
        if key in d_stylo and key in s_stylo and d_stylo[key] is not None and s_stylo[key] is not None:
            diffs.append(abs(float(d_stylo[key]) - float(s_stylo[key])) / scale)
    return round(float(np.mean(diffs)), 4) if diffs else 0.0


def _rank_key(
    entry: Dict[str, Any],
    thresholds: Optional[Dict[str, float]] = None,
    sample_fpr_warning: bool = False,
    sample_style: Optional[Dict[str, Any]] = None,
) -> Tuple[float, ...]:
    """
    Sorting key for candidate selection (lower tuple = better candidate).

    Standard MLX-only mode:
      1) Non-gibberish first (0) vs REJECT_GIBBERISH (1)
      2) PASS (0) vs REJECT_AI / SKIP (1)
      3) Cooled (0) vs non-cooling (1) so a cooling candidate is never shadowed
      4) Sweet-spot over-cooking penalty (ONLY among PASS candidates)
      5) Tell penalty + style distance + unified ai_risk_score (incl. ai_revised_risk)
      6) Higher binoculars_score (so negated)

    Cross-check mode (when `classifier_ai_prob` is present on `entry` and `not sample_fpr_warning`):
      Prioritizes `both_pass` (0) < MLX `PASS` only (1) < non-PASS (2).
      When `sample_fpr_warning == True`, disables classifier tier-demotion and classifier weight
      so a domain-inverted classifier cannot veto or demote human-aligned rewrites.
    """
    v = entry["overall_verdict"]
    is_gib = 1 if v == "REJECT_GIBBERISH" else 0
    not_cooled = 0 if entry.get("cooled") else 1
    doc = entry["document"]
    risk = float(doc.get("ai_risk_score") or 0.0)
    ai_rev_risk = float(doc.get("ai_revised_risk") or 0.0)
    pg_align_risk = float(doc.get("pangram_alignment_risk") or 0.0)
    ppl = doc.get("ppl")
    sweet_max = float(
        (thresholds or DEFAULT_THRESHOLDS).get("sweet_spot_ppl_max", DEFAULT_THRESHOLDS["sweet_spot_ppl_max"])
    )
    bino = doc.get("binoculars_score")
    neg_bino = -float(bino) if bino is not None else -float(ppl or 0.0)

    # Anti-Goodharting tell penalty & sample stylometric convergence
    all_tells: List[str] = []
    for p_item in entry.get("paragraphs") or []:
        if p_item.get("is_prose", True):
            all_tells.extend(p_item.get("lexical_tells") or [])
    turnitin_tell_count = sum(1 for t in all_tells if t.startswith("turnitin_"))
    tell_penalty = round(0.5 * len(all_tells) + 1.5 * turnitin_tell_count, 3)
    style_penalty = _compute_entry_style_penalty(doc, sample_style)

    cls_prob = entry.get("classifier_ai_prob")
    if cls_prob is not None and not sample_fpr_warning:
        agreement = entry.get("agreement")
        if agreement is None:
            cls_verdict = entry.get("classifier_verdict")
            if cls_verdict is None:
                cls_verdict = _classifier_verdict(float(cls_prob))
            agreement = _cross_check_agreement(v, cls_verdict)
        if agreement == "both_pass":
            pass_tier = 0
        elif v == "PASS":
            pass_tier = 1
        else:
            pass_tier = 2

        if pass_tier == 0 and ppl is not None and ppl > sweet_max:
            overcook_penalty = round((float(ppl) - sweet_max) / 10.0, 3)
        else:
            overcook_penalty = 0.0
        effective_tell_penalty = tell_penalty if pass_tier == 0 else 0.0
        effective_style_penalty = style_penalty if pass_tier == 0 else 0.0
        combined_score = round(
            risk + 50.0 * float(cls_prob) + 15.0 * overcook_penalty + 2.0 * effective_tell_penalty + 8.0 * effective_style_penalty + 0.15 * ai_rev_risk + 0.15 * pg_align_risk,
            3,
        )
        return (is_gib, pass_tier, not_cooled, combined_score, overcook_penalty, effective_tell_penalty, effective_style_penalty, risk, neg_bino)

    not_pass = 0 if v == "PASS" else 1
    if not_pass == 0 and ppl is not None and ppl > sweet_max:
        overcook_penalty = round((float(ppl) - sweet_max) / 10.0, 3)
    else:
        overcook_penalty = 0.0
    effective_tell_penalty = tell_penalty if not_pass == 0 else 0.0
    effective_style_penalty = style_penalty if not_pass == 0 else 0.0
    return (is_gib, not_pass, not_cooled, overcook_penalty, effective_tell_penalty, effective_style_penalty, round(risk + 0.15 * ai_rev_risk + 0.15 * pg_align_risk, 3), neg_bino)


def format_score_human(report: Dict[str, Any], label: str) -> str:
    lines: List[str] = []
    doc = report["document"]
    m = report["models"]
    lines.append(f"=== AI Predictability Report: {label} ===")
    lines.append(
        f"Models [{m.get('preset', 'fast')}]: {m['performer']}"
        + (f" + {m['observer']} (Binoculars)" if m["observer"] else " (single-model)")
        + f" | load={report['timing_seconds']['model_load']}s score={report['timing_seconds']['scoring']}s"
    )
    if "sample_baseline" in report and report["sample_baseline"]:
        sb = report["sample_baseline"]
        lines.append(
            f"Calibrated to --sample: bino={sb['binoculars_score']} ppl={sb['ppl']} "
            f"top10={sb['top10_pct']}% purple={sb['rank1000plus_pct']}% -> "
            f"min_bino={report['thresholds']['min_binoculars']}, "
            f"min_ppl_hard={report['thresholds']['min_ppl_hard']}, "
            f"min_ppl_comp={report['thresholds']['min_ppl_compound']}, "
            f"hard_max_top10={report['thresholds']['hard_max_top10_pct']}%, "
            f"max_purple={report['thresholds']['max_rank1000plus_pct']}%"
        )
    if report.get("stylometric_distance"):
        lines.append(f"Stylometric distance ({report['stylometric_distance']['summary']})")
    if report.get("pangram") or report.get("pangram_meta"):
        pg = report.get("pangram")
        pg_meta = report.get("pangram_meta") or {}
        if isinstance(pg, dict) and pg.get("mode") == "targeted":
            skip_str = f", skipped={pg.get('skipped_reason')}" if pg.get("skipped_reason") else ""
            lines.append(
                f"Pangram [targeted/{pg.get('scope', 'auto')}, {pg.get('model', 'default')}]: "
                f"cache_hits={pg.get('cache_hits', 0)}, live_calls={pg.get('live_calls_made', 0)}, "
                f"budget={pg.get('budget_used')}/{pg.get('budget_limit')}, "
                f"exhausted={pg.get('budget_exhausted', False)}{skip_str}"
            )
            for seg in pg.get("probed_segments") or []:
                t_type = seg.get("target_type", "segment")
                if t_type == "paragraph":
                    id_str = f"P{seg.get('paragraph_id')}"
                else:
                    id_str = f"W{seg.get('window_id')} P{seg.get('paragraph_ids', [])}"
                if seg.get("status") == "ok" and isinstance(seg.get("result"), dict):
                    sres = seg["result"]
                    src_tag = "cached" if seg.get("cached") else "live"
                    lines.append(
                        f"  Pangram {id_str} ({src_tag}, {seg.get('word_count', 0)}w): "
                        f"{sres.get('prediction')} (ai={sres.get('fraction_ai')}, "
                        f"human={sres.get('fraction_human')})"
                    )
                else:
                    lines.append(
                        f"  Pangram {id_str} ({seg.get('status')}, {seg.get('word_count', 0)}w)"
                    )
        elif isinstance(pg, dict):
            extra_meta = ""
            if pg_meta:
                extra_meta = (
                    f", cached={pg_meta.get('cached')}, "
                    f"budget={pg_meta.get('budget_used')}/{pg_meta.get('budget_limit')}"
                )
            lines.append(
                f"Pangram [{pg.get('version', 'default')}]: {pg.get('prediction')} "
                f"(ai={pg.get('fraction_ai')}, assisted={pg.get('fraction_ai_assisted')}, "
                f"human={pg.get('fraction_human')}, headline={pg.get('headline')}{extra_meta})"
            )
        elif pg_meta.get("budget_exhausted"):
            lines.append(
                f"Pangram [{pg_meta.get('mode', 'full')}]: budget_blocked "
                f"(budget={pg_meta.get('budget_used')}/{pg_meta.get('budget_limit')})"
            )
    if report.get("cross_check"):
        cc = report["cross_check"]
        sanity_str = ""
        if cc.get("sample_ai_prob") is not None:
            sanity_str = (
                f", sample_ai={cc['sample_ai_prob']:.4f}, "
                f"sample_fpr_warning={cc['sample_fpr_warning']}, "
                f"effective_agreement={cc.get('effective_agreement', cc['agreement'])}"
            )
        lines.append(
            f"Cross-Check [{cc['classifier_model']} on {cc['device']}]: {cc['classifier_verdict']} "
            f"(doc_ai_prob={cc['document_ai_prob']:.4f}, thresh={cc['threshold']}, "
            f"flagged_paras={cc['flagged_paragraphs']}, agreement={cc['agreement']}{sanity_str}, "
            f"load={cc['load_seconds']}s score={cc['scoring_seconds']}s)"
        )
    lines.append(
        f"OVERALL VERDICT: {report['overall_verdict']} "
        f"(hot_paragraphs={report['hot_paragraphs']}, flagged_windows={report.get('flagged_windows', [])}, "
        f"worst_bino={report['worst_binoculars_score']}, "
        f"doc_risk={doc['ai_risk_score']}/100 [pred={doc.get('predictability_risk', doc['ai_risk_score'])}, "
        f"ai_rev={doc.get('ai_revised_risk', 0.0)}])"
    )
    lines.append(
        f"Document: words={doc['word_count']} tokens={doc['token_count']} "
        f"bino={doc['binoculars_score']} z_fd={doc.get('fast_detect_z')} "
        f"ppl={doc['ppl']} base_ppl={doc['base_ppl']} | "
        f"GLTR top10={doc['top10_pct']}% 11-100={doc['rank11_100_pct']}% "
        f"101-1k={doc['rank101_1000_pct']}% >1k={doc['rank1000plus_pct']}% | "
        f"sent_nll_std={doc['sentence_nll_std']} sent_ppl_std={doc['sentence_ppl_std']}"
    )
    lines.append("")
    lines.append("Paragraphs:")
    for p in report["paragraphs"]:
        if not p["is_prose"]:
            lines.append(f"  [P{p['paragraph_id']}] SKIP (heading) | {p['preview']}")
            continue
        lines.append(
            f"  [P{p['paragraph_id']}] {p['verdict']:<16} risk={p['ai_risk_score']:5.1f} "
            f"bino={str(p['binoculars_score']):>6} ppl={str(p['ppl']):>5} "
            f"top10={p['top10_pct']:5.1f}% >1k={p['rank1000plus_pct']:4.1f}% "
            f"nll_std={p['sentence_nll_std']:.3f} ppl_std={p['sentence_ppl_std']:5.1f}"
        )
        if p["reasons"]:
            lines.append(f"       reasons: {'; '.join(p['reasons'])}")
        if p["verdict"] in ("REJECT_AI", "REJECT_GIBBERISH") and p["hot_sentences"]:
            hs = p["hot_sentences"][0]
            lines.append(
                f"       hottest sentence (bino={hs['binoculars_score']}, ppl={hs['ppl']}, top10={hs['top10_pct']}%): "
                f"{hs['text'][:120]}{'...' if len(hs['text']) > 120 else ''}"
            )
        if p["verdict"] == "REJECT_AI" and p["longest_top10_runs"]:
            tr = p["longest_top10_runs"][0]
            lines.append(
                f"       longest Top-10 run ({tr['token_length']} toks): \"{tr['text'][:100]}\""
            )
        if p.get("sweet_spot_warning"):
            lines.append(
                f"       sweet_spot_warning: ppl={p['ppl']} exceeds human sweet-spot ceiling "
                f"({report['thresholds'].get('sweet_spot_ppl_max', DEFAULT_THRESHOLDS['sweet_spot_ppl_max'])}); avoid over-cooking prose"
            )
        if p.get("amber_warning"):
            lines.append(
                f"       amber_warning: ai_revised_risk={p.get('ai_revised_risk', 0.0):.1f} "
                f"(pangram_align={p.get('pangram_alignment_risk', 0.0):.1f}) in Pangram amber zone; target < 35.0"
            )
        if p.get("lexical_tells"):
            lines.append(f"       lexical_tells: {', '.join(p['lexical_tells'])}")
        if p.get("echo_overlap_with_prev", 0.0) > 0.15:
            lines.append(
                f"       echo_overlap_with_prev: {p['echo_overlap_with_prev']:.3f} (high left-context echo)"
            )

    if len(report["sliding_windows"]) > 1:
        lines.append("")
        lines.append("Sliding Windows:")
        for w in report["sliding_windows"]:
            lines.append(
                f"  [W{w['window_id']} S{w['sentence_range'][0]}-S{w['sentence_range'][1]} P{w['paragraph_ids']}] "
                f"{w['verdict']:<16} bino={str(w['binoculars_score']):>6} ppl={str(w['ppl']):>5} "
                f"top10={w['top10_pct']:5.1f}% >1k={w['rank1000plus_pct']:4.1f}%"
            )
    return "\n".join(lines)


def format_compare_human(result: Dict[str, Any]) -> str:
    lines: List[str] = []
    m = result["models"]
    lines.append("=== Best-of-N Candidate Comparison ===")
    lines.append(
        f"Models [{m.get('preset', 'fast')}]: {m['performer']}"
        + (f" + {m['observer']} (Binoculars)" if m["observer"] else " (single-model)")
        + f" | load={result['timing_seconds']['model_load']}s total_score={result['timing_seconds']['scoring']}s"
    )
    if result.get("stylometric_distance"):
        lines.append(f"Stylometric distance ({result['stylometric_distance']['summary']})")
    if result.get("cross_check_meta"):
        ccm = result["cross_check_meta"]
        lines.append(
            f"Cross-Check [{ccm['classifier_model']} on {ccm['device']}]: "
            f"thresh={ccm['threshold']} load={ccm['load_seconds']}s score={ccm['scoring_seconds']}s"
        )
    if result.get("cross_check_sample_sanity"):
        ccs = result["cross_check_sample_sanity"]
        lines.append(
            f"Cross-Check Sample Sanity: sample_ai_prob={ccs['sample_ai_prob']:.4f} "
            f"(sample_fpr_warning={ccs['sample_fpr_warning']}, trusted={ccs['cross_check_trusted']})"
        )
    if result.get("pangram") or result.get("pangram_meta"):
        pg = result.get("pangram") or {}
        pg_meta = result.get("pangram_meta") or {}
        if pg.get("mode") == "targeted":
            skip_str = f", skipped={pg.get('skipped_reason')}" if pg.get("skipped_reason") else ""
            rec_res = pg.get("recommended")
            rec_str = (
                f"ai={rec_res.get('fraction_ai')}, human={rec_res.get('fraction_human')}"
                if isinstance(rec_res, dict)
                else f"status={pg.get('status', 'none')}"
            )
            lines.append(
                f"Pangram [targeted, {pg.get('model', 'default')}]: recommended={pg.get('recommended_path') or 'None'} "
                f"({rec_str}, cached={pg.get('cached', False)}, "
                f"budget={pg.get('budget_used')}/{pg.get('budget_limit')}, "
                f"exhausted={pg.get('budget_exhausted', False)}{skip_str})"
            )
        elif isinstance(pg, dict) and pg:
            orig_pg = pg.get("original")
            rec_pg = pg.get("recommended")
            orig_s = f"ai={orig_pg.get('fraction_ai')}" if isinstance(orig_pg, dict) else "none"
            rec_s = f"ai={rec_pg.get('fraction_ai')}" if isinstance(rec_pg, dict) else "none"
            lines.append(
                f"Pangram [full]: orig=({orig_s}), recommended=({rec_s}), "
                f"budget={pg_meta.get('budget_used')}/{pg_meta.get('budget_limit')}, "
                f"exhausted={pg_meta.get('budget_exhausted', False)}"
            )
    ctx = result.get("context") or {}
    if ctx.get("mode") == "doc_paragraph":
        lines.append(
            f"Context: paragraphs 1..{ctx['paragraph'] - 1} of {ctx['doc']} "
            f"(targeting P{ctx['paragraph']}, prefix_chars={ctx['prefix_chars']})"
        )
    elif ctx.get("mode") == "context_file":
        lines.append(
            f"Context: {ctx['context_file']} (prefix_chars={ctx['prefix_chars']})"
        )
    orig = result["original"]
    od = orig["document"]
    orig_cc_str = (
        f" | cls_ai={orig['classifier_ai_prob']:.4f} ({orig['classifier_verdict']}, {orig['agreement']})"
        if orig.get("classifier_ai_prob") is not None
        else ""
    )
    lines.append(
        f"ORIGINAL ({orig['path']}): {orig['overall_verdict']} | "
        f"risk={od['ai_risk_score']} bino={od['binoculars_score']} ppl={od['ppl']} "
        f"top10={od['top10_pct']}% >1k={od['rank1000plus_pct']}% "
        f"nll_std={od['sentence_nll_std']} ppl_std={od['sentence_ppl_std']}{orig_cc_str}"
    )
    lines.append("")
    lines.append("Ranked Candidates (best -> worst):")
    for rank_i, c in enumerate(result["ranking"], start=1):
        cd = c["document"]
        d = c["delta_vs_orig"]
        star = (
            " <-- WINNER"
            if (rank_i == 1 and result["recommended_candidate"] == c["path"])
            else ""
        )
        cc_str = (
            f" cls_ai={c['classifier_ai_prob']:.4f} (dCls={c['delta_classifier_ai_prob']:+.4f}, {c['agreement']})"
            if c.get("classifier_ai_prob") is not None
            else ""
        )
        lines.append(
            f"  #{rank_i} {c['path']}: {c['overall_verdict']:<16} risk={cd['ai_risk_score']:5.1f} "
            f"(dRisk={d['ai_risk_score']:+5.1f}) bino={str(cd['binoculars_score']):>6} "
            f"(dBino={str(d['binoculars_score']):>7}) ppl={cd['ppl']:5.1f} "
            f"top10={cd['top10_pct']:5.1f}% >1k={cd['rank1000plus_pct']:4.1f}% "
            f"ppl_std={cd['sentence_ppl_std']:5.1f}{cc_str}{star}"
        )
        if c["document"]["reasons"]:
            lines.append(f"       reasons: {'; '.join(c['document']['reasons'])}")

    lines.append("")
    if result["recommended_candidate"]:
        lines.append(
            f"RECOMMENDED: {result['recommended_candidate']} "
            f"(verdict={result['recommended_verdict']}, cooled={result['cooled']})"
        )
    else:
        lines.append("RECOMMENDED: NONE (all candidates rejected as gibberish or failed to cool)")
    return "\n".join(lines)


class _TrackExplicitAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, f"_explicit_{self.dest}", True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai_detector.py",
        description="Local Apple Silicon (MLX) AI predictability detector (Binoculars + GLTR + Burstiness).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common_flags(sp: argparse.ArgumentParser) -> None:
        sp.add_argument(
            "--sample",
            type=str,
            default=None,
            help="Optional path to user's own human writing sample for threshold calibration.",
        )
        sp.add_argument(
            "--calibration-file",
            type=str,
            default=None,
            help="Optional JSON calibration file with `thresholds` and/or `priors` overrides.",
        )
        sp.add_argument(
            "--calibration-profile",
            type=str,
            choices=("default", "pangram"),
            default="default",
            help="Baseline calibration profile ('default' or stricter 'pangram'; overridable by --calibration-file / --sample).",
        )
        sp.add_argument(
            "--preset",
            type=str,
            choices=("fast", "strong"),
            default="fast",
            help=(
                "Model pair preset: 'fast' = Qwen2.5-1.5B-Instruct-4bit + Qwen2.5-1.5B-4bit (default, cached); "
                "'strong' = Qwen2.5-3B-Instruct-4bit + Qwen2.5-3B-4bit. Overridable via --model/--observer-model."
            ),
        )
        sp.add_argument(
            "--model",
            type=str,
            default=None,
            help=(
                f"Performer (Instruct) MLX model repo/path (overrides --preset; "
                f"default for 'fast' preset: {DEFAULT_PERFORMER_MODEL})."
            ),
        )
        sp.add_argument(
            "--observer-model",
            type=str,
            default=None,
            help=(
                f"Observer (Base) MLX model repo/path for Binoculars "
                f"(overrides --preset; default for 'fast' preset: {DEFAULT_OBSERVER_MODEL}; "
                f"omitting with a custom --model runs single-model mode)."
            ),
        )
        sp.add_argument(
            "--single-model",
            action="store_true",
            help="Use only the performer model (skip observer/Binoculars for lower RAM).",
        )
        sp.add_argument(
            "--pangram",
            action="store_true",
            help="Optional full-document opt-in check via Pangram API (reserve for final verification).",
        )
        sp.add_argument(
            "--pangram-probe",
            action="store_true",
            help="Cost-aware targeted Pangram probe of locally flagged hot paragraphs/windows only.",
        )
        sp.add_argument(
            "--pangram-model",
            type=str,
            default="default",
            help="Pangram model identifier when --pangram or --pangram-probe is active (default: default).",
        )
        sp.add_argument(
            "--pangram-budget",
            type=int,
            default=DEFAULT_PANGRAM_BUDGET,
            help=f"Maximum live Pangram API calls permitted (default: {DEFAULT_PANGRAM_BUDGET}; 0 = cache-only).",
        )
        sp.add_argument(
            "--pangram-budget-file",
            type=str,
            default=None,
            help="Optional JSON file persisting live Pangram call count across invocations.",
        )
        sp.add_argument(
            "--pangram-cache-dir",
            type=str,
            default=None,
            help=f"Directory for SHA-256 Pangram response cache (default: {DEFAULT_PANGRAM_CACHE_DIR}).",
        )
        sp.add_argument(
            "--pangram-log-file",
            type=str,
            default=None,
            help=f"JSONL path for privacy-safe Pangram metadata audit log (default: {DEFAULT_PANGRAM_LOG_PATH}).",
        )
        sp.add_argument(
            "--no-pangram-cache",
            action="store_true",
            help="Disable SHA-256 disk caching for Pangram requests.",
        )
        sp.add_argument(
            "--json",
            action="store_true",
            help="Emit machine-readable JSON on stdout.",
        )

    p_score = sub.add_parser("score", help="Score a single document (per-paragraph, sliding-window, and overall).")
    p_score.add_argument(
        "--file",
        type=str,
        default=None,
        help="Path to text/markdown file to score, or '-' for stdin.",
    )
    p_score.add_argument(
        "positional_file",
        nargs="?",
        default=None,
        help="Optional positional path (alias for --file).",
    )
    p_score.add_argument(
        "--window-sentences",
        type=int,
        default=5,
        help="Turnitin-style sliding window size in sentences (default: 5).",
    )
    p_score.add_argument(
        "--window-stride",
        type=int,
        default=2,
        help="Sliding window stride in sentences (default: 2).",
    )
    p_score.add_argument(
        "--pangram-scope",
        type=str,
        choices=("auto", "paragraph", "window"),
        default="auto",
        action=_TrackExplicitAction,
        help="Targeted --pangram-probe selection scope: auto (default), paragraph, or window.",
    )
    p_score.add_argument(
        "--pangram-targets",
        type=str,
        default=None,
        help="Comma-separated 1-indexed prose paragraph IDs to probe with --pangram-probe.",
    )
    p_score.add_argument(
        "--pangram-max-targets",
        type=int,
        default=3,
        action=_TrackExplicitAction,
        help="Maximum segments to probe in --pangram-probe mode (default: 3).",
    )
    p_score.add_argument(
        "--cross-check",
        action="store_true",
        help=(
            f"Also run an independent RoBERTa/DeBERTa AI classifier ({DEFAULT_CLASSIFIER_MODEL}) "
            "to verify cross-family agreement."
        ),
    )
    p_score.add_argument(
        "--classifier-model",
        type=str,
        default=DEFAULT_CLASSIFIER_MODEL,
        help=f"HuggingFace sequence-classification model for --cross-check (default: {DEFAULT_CLASSIFIER_MODEL}).",
    )
    p_score.add_argument(
        "--classifier-threshold",
        type=float,
        default=DEFAULT_CLASSIFIER_THRESHOLD,
        help=f"AI probability threshold for --cross-check classifier (default: {DEFAULT_CLASSIFIER_THRESHOLD}).",
    )
    add_common_flags(p_score)

    p_cmp = sub.add_parser("compare", help="Compare and rank candidate rewrites against an original in one model load.")
    p_cmp.add_argument(
        "--orig",
        type=str,
        default=None,
        help="Path to original paragraph/document file (optional if --doc and --paragraph are provided).",
    )
    p_cmp.add_argument(
        "--candidates",
        nargs="+",
        required=True,
        help="Paths to candidate rewrite files (e.g. candA.txt candB.txt candC.txt).",
    )
    p_cmp.add_argument(
        "--doc",
        type=str,
        default=None,
        help="Full document path for in-context scoring (pair with --paragraph <k> to condition on paragraphs 1..k-1).",
    )
    p_cmp.add_argument(
        "--paragraph",
        type=int,
        default=None,
        help="1-indexed paragraph_id inside --doc (uses preceding text as left context matching full-doc `score`).",
    )
    p_cmp.add_argument(
        "--context",
        type=str,
        default=None,
        help="Optional path to preceding context file (conditioned on, excluded from target paragraph metrics).",
    )
    p_cmp.add_argument(
        "--max-prefix-tokens",
        type=int,
        default=DEFAULT_MAX_PREFIX_TOKENS,
        help=(
            f"Maximum preceding context tokens conditioned on in `compare` (default: {DEFAULT_MAX_PREFIX_TOKENS}, "
            "matching full-doc chunk overlap for O(1) runtime on long theses)."
        ),
    )
    p_cmp.add_argument(
        "--cross-check",
        action="store_true",
        help=(
            f"Also run an independent RoBERTa/DeBERTa AI classifier ({DEFAULT_CLASSIFIER_MODEL}) "
            "loaded once per `compare` call for joint MLX + classifier candidate voting."
        ),
    )
    p_cmp.add_argument(
        "--classifier-model",
        type=str,
        default=DEFAULT_CLASSIFIER_MODEL,
        help=f"HuggingFace sequence-classification model for --cross-check (default: {DEFAULT_CLASSIFIER_MODEL}).",
    )
    p_cmp.add_argument(
        "--classifier-threshold",
        type=float,
        default=DEFAULT_CLASSIFIER_THRESHOLD,
        help=f"AI probability threshold for --cross-check classifier (default: {DEFAULT_CLASSIFIER_THRESHOLD}).",
    )
    add_common_flags(p_cmp)

    return parser


def _parse_pangram_targets(raw: Optional[str], parser: argparse.ArgumentParser) -> Optional[List[int]]:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if not parts or any(not p for p in parts):
        parser.error("--pangram-targets must be a comma-separated list of positive integers.")
    deduped: List[int] = []
    seen: set[int] = set()
    for part in parts:
        try:
            pid = int(part)
        except ValueError:
            parser.error(f"Invalid paragraph ID in --pangram-targets: {part!r}")
        if pid < 1:
            parser.error(f"Paragraph IDs in --pangram-targets must be >= 1 (got {pid}).")
        if pid not in seen:
            seen.add(pid)
            deduped.append(pid)
    return deduped


def _extract_window_span_text(text: str, window: Dict[str, Any], para_text_map: Dict[int, str]) -> str:
    cr = window.get("char_range")
    if isinstance(cr, (list, tuple)) and len(cr) == 2:
        s_pos, e_pos = int(cr[0]), int(cr[1])
        if 0 <= s_pos < e_pos <= len(text):
            return text[s_pos:e_pos]
    sr = window.get("sentence_range")
    if isinstance(sr, (list, tuple)) and len(sr) == 2:
        s_start, s_end = int(sr[0]), int(sr[1])
        all_sents: List[SpanRecord] = []
        for p in split_paragraphs(text):
            if p.is_prose:
                all_sents.extend(split_sentences(p.text, base_offset=p.start_char))
        if 1 <= s_start <= s_end <= len(all_sents):
            return text[all_sents[s_start - 1].start_char : all_sents[s_end - 1].end_char]
    pids = [int(pid) for pid in (window.get("paragraph_ids") or []) if int(pid) in para_text_map]
    return "\n\n".join(para_text_map[pid] for pid in pids)


def _select_probe_targets(
    text: str,
    report: Dict[str, Any],
    *,
    scope: str,
    explicit_targets: Optional[List[int]],
    max_targets: int,
    max_targets_explicit: bool,
    parser: argparse.ArgumentParser,
) -> List[Dict[str, Any]]:
    raw_paras = split_paragraphs(text)
    para_text_map: Dict[int, str] = {p.index: p.text for p in raw_paras}
    para_reports = list(report.get("paragraphs") or [])
    para_by_id: Dict[int, Dict[str, Any]] = {int(p["paragraph_id"]): p for p in para_reports if "paragraph_id" in p}
    window_reports = list(report.get("sliding_windows") or [])

    if explicit_targets is not None:
        selected_paras: List[Dict[str, Any]] = []
        for pid in explicit_targets:
            p_rep = para_by_id.get(pid)
            if p_rep is None:
                parser.error(f"--pangram-targets paragraph {pid} is out of range (valid IDs: {sorted(para_by_id)}).")
            if not p_rep.get("is_prose", True) or p_rep.get("verdict") == "SKIP":
                parser.error(f"--pangram-targets paragraph {pid} is non-prose or SKIP and cannot be probed.")
            seg_text = para_text_map.get(pid, "")
            if not seg_text.strip():
                parser.error(f"--pangram-targets paragraph {pid} has empty text.")
            selected_paras.append(
                {
                    "target_type": "paragraph",
                    "paragraph_id": pid,
                    "window_id": None,
                    "paragraph_ids": [pid],
                    "text": seg_text,
                }
            )
        if max_targets_explicit:
            return selected_paras[:max_targets]
        return selected_paras

    def _select_paragraph_targets() -> List[Dict[str, Any]]:
        hot_ids = set(int(x) for x in (report.get("hot_paragraphs") or []))
        hot_cands = [
            p for p in para_reports
            if p.get("is_prose", True)
            and p.get("verdict") != "SKIP"
            and (int(p["paragraph_id"]) in hot_ids or p.get("verdict") in ("REJECT_AI", "REJECT_GIBBERISH"))
        ]
        if hot_cands:
            chosen = sorted(hot_cands, key=lambda p: (-float(p.get("ai_risk_score") or 0.0), int(p["paragraph_id"])))
        else:
            amber_cands = [
                p for p in para_reports
                if p.get("is_prose", True)
                and p.get("verdict") != "SKIP"
                and (bool(p.get("amber_warning")) or bool(p.get("sweet_spot_warning")))
            ]
            chosen = sorted(amber_cands, key=lambda p: (-float(p.get("ai_risk_score") or 0.0), int(p["paragraph_id"])))
        out: List[Dict[str, Any]] = []
        for p in chosen[:max_targets]:
            pid = int(p["paragraph_id"])
            seg_text = para_text_map.get(pid, "")
            if seg_text.strip():
                out.append(
                    {
                        "target_type": "paragraph",
                        "paragraph_id": pid,
                        "window_id": None,
                        "paragraph_ids": [pid],
                        "text": seg_text,
                    }
                )
        return out

    def _select_window_targets() -> List[Dict[str, Any]]:
        flagged_w_ids = set(int(x) for x in (report.get("flagged_windows") or []))
        flagged_cands = [
            w for w in window_reports
            if w.get("verdict") != "SKIP"
            and (int(w["window_id"]) in flagged_w_ids or w.get("verdict") in ("REJECT_AI", "REJECT_GIBBERISH"))
        ]
        if flagged_cands:
            chosen = sorted(flagged_cands, key=lambda w: (-float(w.get("ai_risk_score") or 0.0), int(w["window_id"])))
        else:
            amber_w_cands = [
                w for w in window_reports
                if w.get("verdict") != "SKIP" and float(w.get("ai_revised_risk") or 0.0) >= 42.0
            ]
            chosen = sorted(amber_w_cands, key=lambda w: (-float(w.get("ai_risk_score") or 0.0), int(w["window_id"])))
        out: List[Dict[str, Any]] = []
        for w in chosen[:max_targets]:
            wid = int(w["window_id"])
            seg_text = _extract_window_span_text(text, w, para_text_map)
            if seg_text.strip():
                out.append(
                    {
                        "target_type": "window",
                        "paragraph_id": None,
                        "window_id": wid,
                        "paragraph_ids": [int(pid) for pid in (w.get("paragraph_ids") or [])],
                        "text": seg_text,
                    }
                )
        return out

    if scope == "paragraph":
        return _select_paragraph_targets()
    if scope == "window":
        return _select_window_targets()

    # auto: hot_paragraphs -> flagged_windows -> amber/sweet_spot paragraphs
    hot_ids = set(int(x) for x in (report.get("hot_paragraphs") or []))
    if hot_ids or any(p.get("verdict") in ("REJECT_AI", "REJECT_GIBBERISH") for p in para_reports):
        return _select_paragraph_targets()
    flagged_w_ids = set(int(x) for x in (report.get("flagged_windows") or []))
    if flagged_w_ids or any(w.get("verdict") in ("REJECT_AI", "REJECT_GIBBERISH") for w in window_reports):
        return _select_window_targets()
    return _select_paragraph_targets()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.pangram_budget < 0:
        parser.error("--pangram-budget must be >= 0.")
    if args.pangram and args.pangram_probe:
        parser.error("Use either --pangram OR --pangram-probe, not both.")

    explicit_targets: Optional[List[int]] = None
    if args.command == "score":
        if args.pangram_max_targets < 1:
            parser.error("--pangram-max-targets must be >= 1.")
        if not args.pangram_probe and (
            args.pangram_targets is not None
            or getattr(args, "_explicit_pangram_scope", False)
            or getattr(args, "_explicit_pangram_max_targets", False)
        ):
            parser.error(
                "--pangram-targets, --pangram-scope, and --pangram-max-targets can only be used with --pangram-probe."
            )
        explicit_targets = _parse_pangram_targets(args.pangram_targets, parser)

    pangram_active = bool(args.pangram or args.pangram_probe)
    pangram_cache_dir = _resolve_pangram_cache_dir(
        Path(args.pangram_cache_dir) if args.pangram_cache_dir else DEFAULT_PANGRAM_CACHE_DIR
    )
    pangram_log_path = _resolve_pangram_log_path(
        Path(args.pangram_log_file) if args.pangram_log_file else DEFAULT_PANGRAM_LOG_PATH
    )
    pangram_use_cache = not bool(args.no_pangram_cache)
    budget_tracker: Optional[PangramBudgetTracker] = None
    if pangram_active:
        budget_tracker = PangramBudgetTracker(
            max_calls=args.pangram_budget,
            budget_file=Path(args.pangram_budget_file) if args.pangram_budget_file else None,
        )

    # Resolve performer & observer models from --preset with explicit --model/--observer-model overrides
    preset_perf, preset_obs = MODEL_PRESETS[args.preset]
    performer_model_id = args.model if args.model is not None else preset_perf

    if args.single_model:
        observer_model_id = None
        single_model = True
    elif args.observer_model is not None:
        observer_model_id = args.observer_model
        single_model = False
    elif args.model is None or args.model == preset_perf:
        observer_model_id = preset_obs
        single_model = False
    else:
        observer_model_id = None
        single_model = True

    engine = MLXDetectorEngine(
        performer_model_id=performer_model_id,
        observer_model_id=observer_model_id,
        single_model=single_model,
        preset=args.preset,
    )

    sample_baseline: Optional[Dict[str, Any]] = None
    sample_text: Optional[str] = None
    sample_style: Optional[Dict[str, Any]] = None
    thresholds, priors = resolve_calibration_profile(args.calibration_profile)

    if args.calibration_file:
        cal_thresh, cal_priors = load_calibration_file(args.calibration_file)
        thresholds.update(cal_thresh)
        priors.update(cal_priors)

    if args.sample:
        sample_text = read_input_text(args.sample)
        thresholds, sample_baseline = engine.calibrate_from_sample(
            sample_text,
            base_thresholds=thresholds,
            base_priors=priors,
        )
        priors = dict(sample_baseline["calibrated_priors"])
        sample_style = sample_baseline["stylometrics"]

    if args.command == "score":
        target_path = args.file or args.positional_file
        if not target_path:
            parser.error("score requires --file <path> (or '-' for stdin)")
        text = read_input_text(target_path)
        report = engine.analyze_text(
            text=text,
            thresholds=thresholds,
            window_sentences=args.window_sentences,
            window_stride=args.window_stride,
            priors=priors,
            sample_style=sample_style,
        )
        report["file"] = target_path
        report["sample_baseline"] = sample_baseline
        if sample_baseline is not None:
            target_style = compute_stylometric_stats(text)
            report["stylometric_distance"] = compute_stylometric_distance(
                target_doc=report["document"],
                target_style=target_style,
                sample_baseline=sample_baseline,
            )
        else:
            report["stylometric_distance"] = None

        if args.cross_check:
            cls_engine = SequenceClassifierEngine(
                model_id=args.classifier_model,
                threshold=args.classifier_threshold,
            )
            report["cross_check"] = cls_engine.evaluate_document(
                text=text,
                mlx_overall_verdict=report["overall_verdict"],
                min_words=int(thresholds["min_words_for_verdict"]),
                sample_text=sample_text,
            )
        else:
            report["cross_check"] = None

        exit_code = 0
        if args.pangram:
            assert budget_tracker is not None
            try:
                pg_res, pg_meta = execute_pangram_request(
                    text,
                    model=args.pangram_model,
                    cache_dir=pangram_cache_dir,
                    use_cache=pangram_use_cache,
                    budget_tracker=budget_tracker,
                    log_path=pangram_log_path,
                    mode="full",
                )
                report["pangram"] = pg_res
                report["pangram_meta"] = {
                    "mode": "full",
                    "status": "ok",
                    "cached": bool(pg_meta["cached"]),
                    "live_calls_made": 0 if pg_meta["cached"] else 1,
                    "budget_used": budget_tracker.live_calls_used,
                    "budget_limit": budget_tracker.max_calls,
                    "budget_exhausted": False,
                }
            except PangramBudgetExceededError:
                report["pangram"] = None
                report["pangram_meta"] = {
                    "mode": "full",
                    "status": "budget_blocked",
                    "cached": False,
                    "live_calls_made": 0,
                    "budget_used": budget_tracker.live_calls_used,
                    "budget_limit": budget_tracker.max_calls,
                    "budget_exhausted": True,
                }
                exit_code = 2
        elif args.pangram_probe:
            assert budget_tracker is not None
            targets = _select_probe_targets(
                text,
                report,
                scope=args.pangram_scope,
                explicit_targets=explicit_targets,
                max_targets=args.pangram_max_targets,
                max_targets_explicit=bool(getattr(args, "_explicit_pangram_max_targets", False)),
                parser=parser,
            )
            if not targets:
                report["pangram"] = {
                    "mode": "targeted",
                    "scope": args.pangram_scope,
                    "model": args.pangram_model,
                    "targets": [],
                    "probed_segments": [],
                    "skipped_reason": "no_flagged_segments",
                    "cache_hits": 0,
                    "live_calls_made": 0,
                    "budget_used": budget_tracker.live_calls_used,
                    "budget_limit": budget_tracker.max_calls,
                    "budget_exhausted": False,
                }
                report["pangram_meta"] = {
                    "mode": "targeted",
                    "scope": args.pangram_scope,
                    "status": "skipped",
                    "skipped_reason": "no_flagged_segments",
                    "cache_hits": 0,
                    "live_calls_made": 0,
                    "budget_used": budget_tracker.live_calls_used,
                    "budget_limit": budget_tracker.max_calls,
                    "budget_exhausted": False,
                }
            else:
                probed_segments: List[Dict[str, Any]] = []
                cache_hits = 0
                live_calls_made = 0
                budget_exhausted = False
                for tgt in targets:
                    seg_text = tgt["text"]
                    seg_sha, _ = compute_pangram_cache_key(seg_text, model=args.pangram_model)
                    seg_wc = count_words(seg_text)
                    try:
                        seg_res, seg_meta = execute_pangram_request(
                            seg_text,
                            model=args.pangram_model,
                            cache_dir=pangram_cache_dir,
                            use_cache=pangram_use_cache,
                            budget_tracker=budget_tracker,
                            log_path=pangram_log_path,
                            mode="targeted",
                        )
                        if seg_meta["cached"]:
                            cache_hits += 1
                        else:
                            live_calls_made += 1
                        probed_segments.append(
                            {
                                "target_type": tgt["target_type"],
                                "paragraph_id": tgt["paragraph_id"],
                                "window_id": tgt["window_id"],
                                "paragraph_ids": tgt["paragraph_ids"],
                                "text_sha256": seg_sha,
                                "word_count": seg_wc,
                                "status": "ok",
                                "cached": bool(seg_meta["cached"]),
                                "result": seg_res,
                            }
                        )
                    except PangramBudgetExceededError:
                        budget_exhausted = True
                        probed_segments.append(
                            {
                                "target_type": tgt["target_type"],
                                "paragraph_id": tgt["paragraph_id"],
                                "window_id": tgt["window_id"],
                                "paragraph_ids": tgt["paragraph_ids"],
                                "text_sha256": seg_sha,
                                "word_count": seg_wc,
                                "status": "budget_blocked",
                                "cached": False,
                                "result": None,
                            }
                        )
                        break

                ok_count = sum(1 for seg in probed_segments if seg["status"] == "ok")
                target_refs = [
                    {
                        "target_type": t["target_type"],
                        "paragraph_id": t["paragraph_id"],
                        "window_id": t["window_id"],
                        "paragraph_ids": t["paragraph_ids"],
                    }
                    for t in targets
                ]
                status_str = "ok"
                if budget_exhausted:
                    status_str = "partial_budget_blocked" if ok_count > 0 else "budget_blocked"
                    if ok_count == 0:
                        exit_code = 2
                report["pangram"] = {
                    "mode": "targeted",
                    "scope": args.pangram_scope,
                    "model": args.pangram_model,
                    "targets": target_refs,
                    "probed_segments": probed_segments,
                    "cache_hits": cache_hits,
                    "live_calls_made": live_calls_made,
                    "budget_used": budget_tracker.live_calls_used,
                    "budget_limit": budget_tracker.max_calls,
                    "budget_exhausted": budget_exhausted,
                }
                report["pangram_meta"] = {
                    "mode": "targeted",
                    "scope": args.pangram_scope,
                    "status": status_str,
                    "cache_hits": cache_hits,
                    "live_calls_made": live_calls_made,
                    "budget_used": budget_tracker.live_calls_used,
                    "budget_limit": budget_tracker.max_calls,
                    "budget_exhausted": budget_exhausted,
                }
        else:
            report["pangram"] = None
            report["pangram_meta"] = None

        if args.json:
            print(json.dumps(report, indent=2, ensure_ascii=False))
        else:
            print(format_score_human(report, label=target_path))
        return exit_code

    if args.command == "compare":
        t0 = time.perf_counter()

        # Resolve optional left-context conditioning (eliminates cold-start mismatch on P2+)
        if args.context and (args.doc or args.paragraph is not None):
            parser.error("Use either --context <file> OR --doc <file> --paragraph <k>, not both.")
        if (args.doc is not None) != (args.paragraph is not None):
            parser.error("--doc and --paragraph must be supplied together.")
        if not args.orig and not (args.doc and args.paragraph is not None):
            parser.error("compare requires --orig <path> (or --doc <path> --paragraph <k>).")

        prefix_text = ""
        context_info: Dict[str, Any] = {
            "mode": "none",
            "doc": None,
            "paragraph": None,
            "context_file": None,
            "prefix_chars": 0,
        }
        orig_label = args.orig
        if args.doc and args.paragraph is not None:
            doc_text = read_input_text(args.doc)
            doc_paras = split_paragraphs(doc_text)
            matches = [p for p in doc_paras if p.index == args.paragraph]
            if not matches:
                valid_ids = [p.index for p in doc_paras]
                parser.error(f"Paragraph {args.paragraph} not found in {args.doc} (available: {valid_ids}).")
            target_p = matches[0]
            prefix_text = doc_text[: target_p.start_char]
            context_info = {
                "mode": "doc_paragraph",
                "doc": args.doc,
                "paragraph": args.paragraph,
                "context_file": None,
                "prefix_chars": len(prefix_text),
            }
            if args.orig:
                orig_text = read_input_text(args.orig).strip()
            else:
                orig_text = target_p.text
                orig_label = f"{args.doc}#P{args.paragraph}"
        elif args.context:
            raw_ctx = read_input_text(args.context)
            if raw_ctx.strip():
                prefix_text = raw_ctx if raw_ctx.endswith("\n\n") else (raw_ctx.rstrip() + "\n\n")
            context_info = {
                "mode": "context_file",
                "doc": None,
                "paragraph": None,
                "context_file": args.context,
                "prefix_chars": len(prefix_text),
            }
            orig_text = read_input_text(args.orig).strip()
        else:
            orig_text = read_input_text(args.orig)

        if prefix_text:
            prefix_text, prefix_toks, was_trimmed = engine.trim_prefix_to_max_tokens(
                prefix_text, max_prefix_tokens=args.max_prefix_tokens
            )
            context_info["prefix_chars"] = len(prefix_text)
            context_info["prefix_tokens"] = prefix_toks
            context_info["trimmed"] = was_trimmed
        else:
            context_info["prefix_tokens"] = 0
            context_info["trimmed"] = False

        cls_engine: Optional[SequenceClassifierEngine] = None
        cls_scoring_seconds = 0.0
        orig_cls_prob: Optional[float] = None
        orig_cls_per_model: Optional[Dict[str, float]] = None
        orig_cls_verdict: Optional[str] = None
        orig_agreement: Optional[str] = None
        sample_fpr_warning = False
        cross_check_sample_sanity: Optional[Dict[str, Any]] = None
        if args.cross_check:
            cls_engine = SequenceClassifierEngine(
                model_id=args.classifier_model,
                threshold=args.classifier_threshold,
            )
            if sample_text is not None and sample_text.strip():
                cls_s0 = time.perf_counter()
                s_ai_prob, s_per_model = cls_engine.score_text_breakdown(sample_text)
                cls_scoring_seconds += time.perf_counter() - cls_s0
                sample_fpr_warning = bool(s_ai_prob >= cls_engine.threshold)
                cross_check_sample_sanity = {
                    "sample_ai_prob": s_ai_prob,
                    "sample_fpr_warning": sample_fpr_warning,
                    "per_model_sample": s_per_model,
                    "cross_check_trusted": not sample_fpr_warning,
                }

        orig_rep = engine.analyze_text(
            orig_text,
            thresholds=thresholds,
            window_sentences=5,
            window_stride=2,
            prefix_text=prefix_text,
            priors=priors,
            sample_style=sample_style,
        )
        orig_doc = orig_rep["document"]

        if cls_engine is not None:
            cls_t0 = time.perf_counter()
            orig_cls_prob, orig_cls_per_model = cls_engine.score_text_breakdown(orig_text)
            cls_scoring_seconds += time.perf_counter() - cls_t0
            orig_cls_verdict = _classifier_verdict(orig_cls_prob, cls_engine.threshold)
            orig_agreement = _cross_check_agreement(orig_rep["overall_verdict"], orig_cls_verdict)

        candidates_out: List[Dict[str, Any]] = []
        candidate_texts: Dict[str, str] = {}
        for cand_path in args.candidates:
            c_text = read_input_text(cand_path)
            if prefix_text:
                c_text = c_text.strip()
            candidate_texts[cand_path] = c_text
            c_rep = engine.analyze_text(
                c_text,
                thresholds=thresholds,
                window_sentences=5,
                window_stride=2,
                prefix_text=prefix_text,
                priors=priors,
                sample_style=sample_style,
            )
            c_doc = c_rep["document"]

            d_bino = (
                round(c_doc["binoculars_score"] - orig_doc["binoculars_score"], 4)
                if (c_doc["binoculars_score"] is not None and orig_doc["binoculars_score"] is not None)
                else None
            )
            d_ppl = (
                round(c_doc["ppl"] - orig_doc["ppl"], 2)
                if (c_doc["ppl"] is not None and orig_doc["ppl"] is not None)
                else None
            )
            d_top10 = round(c_doc["top10_pct"] - orig_doc["top10_pct"], 2)
            d_risk = round(c_doc["ai_risk_score"] - orig_doc["ai_risk_score"], 2)
            d_nll_std = (
                round(c_doc["sentence_nll_std"] - orig_doc["sentence_nll_std"], 4)
                if (c_doc["sentence_nll_std"] is not None and orig_doc["sentence_nll_std"] is not None)
                else None
            )
            d_ppl_std = (
                round(c_doc["sentence_ppl_std"] - orig_doc["sentence_ppl_std"], 2)
                if (c_doc["sentence_ppl_std"] is not None and orig_doc["sentence_ppl_std"] is not None)
                else None
            )

            c_cls_fields: Dict[str, Any] = {}
            c_cls_verdict: Optional[str] = None
            d_cls_prob: Optional[float] = None
            if cls_engine is not None and orig_cls_prob is not None and orig_cls_verdict is not None:
                cls_t0 = time.perf_counter()
                c_cls_prob, c_cls_per_model = cls_engine.score_text_breakdown(c_text)
                cls_scoring_seconds += time.perf_counter() - cls_t0
                c_cls_verdict = _classifier_verdict(c_cls_prob, cls_engine.threshold)
                c_agreement = _cross_check_agreement(c_rep["overall_verdict"], c_cls_verdict)
                c_eff_agreement = _effective_cross_check_agreement(c_agreement, sample_fpr_warning)
                d_cls_prob = round(c_cls_prob - orig_cls_prob, 4)
                c_cls_fields = {
                    "classifier_ai_prob": c_cls_prob,
                    "per_model_ai_prob": c_cls_per_model,
                    "classifier_verdict": c_cls_verdict,
                    "agreement": c_agreement,
                    "effective_agreement": c_eff_agreement,
                    "delta_classifier_ai_prob": d_cls_prob,
                }

            cooled = _compute_candidate_cooled(
                orig_verdict=orig_rep["overall_verdict"],
                cand_verdict=c_rep["overall_verdict"],
                d_risk=d_risk,
                d_ppl=d_ppl,
                d_top10=d_top10,
                d_bino=d_bino,
                orig_cls_verdict=orig_cls_verdict,
                cand_cls_verdict=c_cls_verdict,
                d_cls_prob=d_cls_prob,
                sample_fpr_warning=sample_fpr_warning,
            )

            cand_entry: Dict[str, Any] = {
                "path": cand_path,
                "overall_verdict": c_rep["overall_verdict"],
                "needs_rewrite": c_rep["needs_rewrite"],
                "hot_paragraphs": c_rep["hot_paragraphs"],
                "cooled": cooled,
                **c_cls_fields,
                "delta_vs_orig": {
                    "ai_risk_score": d_risk,
                    "binoculars_score": d_bino,
                    "ppl": d_ppl,
                    "top10_pct": d_top10,
                    "sentence_nll_std": d_nll_std,
                    "sentence_ppl_std": d_ppl_std,
                },
                "document": c_doc,
                "paragraphs": c_rep["paragraphs"],
            }
            candidates_out.append(cand_entry)

        ranking = sorted(
            candidates_out,
            key=lambda e: _rank_key(
                e,
                thresholds=thresholds,
                sample_fpr_warning=sample_fpr_warning,
                sample_style=sample_style,
            ),
        )
        best = ranking[0] if ranking else None
        recommended, recommended_verdict, top_cooled = _select_recommended_candidate(ranking)
        has_cooled_winner = top_cooled

        if sample_baseline is not None:
            if has_cooled_winner and best is not None:
                cmp_doc = best["document"]
                cmp_text = candidate_texts[best["path"]]
            else:
                cmp_doc = orig_doc
                cmp_text = orig_text
            stylometric_distance: Optional[Dict[str, Any]] = compute_stylometric_distance(
                target_doc=cmp_doc,
                target_style=compute_stylometric_stats(cmp_text),
                sample_baseline=sample_baseline,
            )
        else:
            stylometric_distance = None

        orig_entry: Dict[str, Any] = {
            "path": orig_label,
            "overall_verdict": orig_rep["overall_verdict"],
            "needs_rewrite": orig_rep["needs_rewrite"],
            "hot_paragraphs": orig_rep["hot_paragraphs"],
            "document": orig_doc,
            "paragraphs": orig_rep["paragraphs"],
        }
        cross_check_meta: Optional[Dict[str, Any]] = None
        if cls_engine is not None and orig_cls_prob is not None and orig_cls_verdict is not None:
            orig_entry["classifier_ai_prob"] = orig_cls_prob
            orig_entry["per_model_ai_prob"] = orig_cls_per_model
            orig_entry["classifier_verdict"] = orig_cls_verdict
            orig_entry["agreement"] = orig_agreement
            orig_entry["effective_agreement"] = _effective_cross_check_agreement(
                orig_agreement or "both_reject", sample_fpr_warning
            )
            orig_entry["delta_classifier_ai_prob"] = 0.0
            cross_check_meta = {
                "classifier_model": cls_engine.model_id,
                "device": cls_engine.device,
                "threshold": cls_engine.threshold,
                "load_seconds": cls_engine.load_seconds,
                "scoring_seconds": round(cls_scoring_seconds, 3),
            }

        result = {
            "models": {
                "preset": engine.preset,
                "performer": engine.performer_model_id,
                "observer": engine.observer_model_id,
                "mode": "single_model" if engine.single_model else "binoculars_dual",
            },
            "timing_seconds": {
                "model_load": engine.load_seconds,
                "scoring": round(time.perf_counter() - t0, 3),
            },
            "thresholds": thresholds,
            "sample_baseline": sample_baseline,
            "stylometric_distance": stylometric_distance,
            "cross_check_meta": cross_check_meta,
            "cross_check_sample_sanity": cross_check_sample_sanity,
            "pangram": None,
            "pangram_meta": None,
            "context": context_info,
            "original": orig_entry,
            "ranking": ranking,
            "recommended_candidate": recommended,
            "recommended_verdict": recommended_verdict,
            "cooled": top_cooled,
        }

        exit_code = 0
        if args.pangram:
            assert budget_tracker is not None
            cache_hits = 0
            live_calls_made = 0
            budget_exhausted = False
            orig_pg: Optional[Dict[str, Any]] = None
            rec_pg: Optional[Dict[str, Any]] = None
            try:
                orig_pg, orig_meta = execute_pangram_request(
                    orig_text,
                    model=args.pangram_model,
                    cache_dir=pangram_cache_dir,
                    use_cache=pangram_use_cache,
                    budget_tracker=budget_tracker,
                    log_path=pangram_log_path,
                    mode="compare",
                )
                if orig_meta["cached"]:
                    cache_hits += 1
                else:
                    live_calls_made += 1
                if recommended and recommended in candidate_texts:
                    rec_pg, rec_meta = execute_pangram_request(
                        candidate_texts[recommended],
                        model=args.pangram_model,
                        cache_dir=pangram_cache_dir,
                        use_cache=pangram_use_cache,
                        budget_tracker=budget_tracker,
                        log_path=pangram_log_path,
                        mode="compare",
                    )
                    if rec_meta["cached"]:
                        cache_hits += 1
                    else:
                        live_calls_made += 1
            except PangramBudgetExceededError:
                budget_exhausted = True

            pg_payload: Dict[str, Any] = {
                "original": orig_pg,
                "recommended": rec_pg,
            }
            if budget_exhausted:
                if orig_pg is None:
                    pg_status = "budget_blocked"
                    pg_payload["status"] = "budget_blocked"
                    exit_code = 2
                else:
                    pg_status = "partial_budget_blocked"
                    pg_payload["status"] = "partial_budget_blocked"
            else:
                pg_status = "ok"
            result["pangram"] = pg_payload
            result["pangram_meta"] = {
                "mode": "full",
                "status": pg_status,
                "cache_hits": cache_hits,
                "live_calls_made": live_calls_made,
                "budget_used": budget_tracker.live_calls_used,
                "budget_limit": budget_tracker.max_calls,
                "budget_exhausted": budget_exhausted,
            }
        elif args.pangram_probe:
            assert budget_tracker is not None
            if not recommended or recommended not in candidate_texts:
                result["pangram"] = {
                    "mode": "targeted",
                    "model": args.pangram_model,
                    "recommended": None,
                    "skipped_reason": "no_cooled_recommended_candidate",
                    "cache_hits": 0,
                    "live_calls_made": 0,
                    "budget_used": budget_tracker.live_calls_used,
                    "budget_limit": budget_tracker.max_calls,
                    "budget_exhausted": False,
                }
                result["pangram_meta"] = {
                    "mode": "targeted",
                    "status": "skipped",
                    "skipped_reason": "no_cooled_recommended_candidate",
                    "cache_hits": 0,
                    "live_calls_made": 0,
                    "budget_used": budget_tracker.live_calls_used,
                    "budget_limit": budget_tracker.max_calls,
                    "budget_exhausted": False,
                }
            else:
                try:
                    rec_res, rec_meta = execute_pangram_request(
                        candidate_texts[recommended],
                        model=args.pangram_model,
                        cache_dir=pangram_cache_dir,
                        use_cache=pangram_use_cache,
                        budget_tracker=budget_tracker,
                        log_path=pangram_log_path,
                        mode="targeted",
                    )
                    is_cached = bool(rec_meta["cached"])
                    result["pangram"] = {
                        "mode": "targeted",
                        "model": args.pangram_model,
                        "recommended": rec_res,
                        "recommended_path": recommended,
                        "status": "ok",
                        "cached": is_cached,
                        "cache_hits": 1 if is_cached else 0,
                        "live_calls_made": 0 if is_cached else 1,
                        "budget_used": budget_tracker.live_calls_used,
                        "budget_limit": budget_tracker.max_calls,
                        "budget_exhausted": False,
                    }
                    result["pangram_meta"] = {
                        "mode": "targeted",
                        "status": "ok",
                        "cached": is_cached,
                        "cache_hits": 1 if is_cached else 0,
                        "live_calls_made": 0 if is_cached else 1,
                        "budget_used": budget_tracker.live_calls_used,
                        "budget_limit": budget_tracker.max_calls,
                        "budget_exhausted": False,
                    }
                except PangramBudgetExceededError:
                    result["pangram"] = {
                        "mode": "targeted",
                        "model": args.pangram_model,
                        "recommended": None,
                        "recommended_path": recommended,
                        "status": "budget_blocked",
                        "cached": False,
                        "cache_hits": 0,
                        "live_calls_made": 0,
                        "budget_used": budget_tracker.live_calls_used,
                        "budget_limit": budget_tracker.max_calls,
                        "budget_exhausted": True,
                    }
                    result["pangram_meta"] = {
                        "mode": "targeted",
                        "status": "budget_blocked",
                        "cached": False,
                        "cache_hits": 0,
                        "live_calls_made": 0,
                        "budget_used": budget_tracker.live_calls_used,
                        "budget_limit": budget_tracker.max_calls,
                        "budget_exhausted": True,
                    }
                    exit_code = 2

        if args.json:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            print(format_compare_human(result))
        return exit_code

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
