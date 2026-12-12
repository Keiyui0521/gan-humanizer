"""Automated unit and live MLX/RoBERTa integration tests for ai_detector.py."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DETECTOR_PATH = REPO_ROOT / "skills" / "gan-humanizer" / "scripts" / "ai_detector.py"


def _load_detector_module():
    spec = importlib.util.spec_from_file_location("ai_detector", DETECTOR_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ai_detector"] = mod
    spec.loader.exec_module(mod)
    return mod


det = _load_detector_module()


# ---------------------------------------------------------------------------
# Fast zero-model unit & regression tests
# ---------------------------------------------------------------------------


def test_split_paragraphs_headings_and_offsets():
    text = "# Introduction\n\nFirst paragraph here with enough words.\n\n---\n\nSecond paragraph follows cleanly."
    paras = det.split_paragraphs(text)
    assert len(paras) == 4
    assert paras[0].is_prose is False
    assert paras[1].is_prose is True
    assert paras[2].is_prose is False
    assert paras[3].is_prose is True
    for p in paras:
        assert text[p.start_char : p.end_char] == p.text


def test_split_sentences_academic_abbreviations_and_decimals():
    text = (
        "Lewis (1981) and Ahmed et al. examine Newcomb's Problem (e.g. Fig. 2, p. 14). "
        "The threshold sits at 11.40 across trials. Does this hold?"
    )
    sents = det.split_sentences(text)
    assert len(sents) == 3
    assert "e.g. Fig. 2, p. 14)." in sents[0].text
    assert "11.40" in sents[1].text
    assert sents[2].text == "Does this hold?"
    for s in sents:
        assert text[s.start_char : s.end_char] == s.text


def test_detect_lexical_tells_and_pair_noun_regression():
    ai_para = (
        "Moreover, this pivotal study delves into the tapestry of modern ethics, "
        "highlighting its enduring impact. Furthermore, it plays a crucial role."
    )
    tells = det.detect_lexical_tells(ai_para)
    assert "cliche:delve" in tells
    assert "cliche:pivotal" in tells
    assert "cliche:tapestry" in tells
    assert "cliche:crucial_role" in tells
    assert "transition_opener:Moreover," in tells
    assert "transition_overuse:2x" in tells
    assert "participle_padding:highlighting" in tells

    # Regression: "an extra pair of eyes" is a noun phrase, NOT a verb duplicating "Paired"
    prev_p = "Paired with a classroom webcam, the software tracks gaze shifts reliably."
    curr_p = "Giving teachers an extra pair of eyes during lab sessions helps struggling students."
    tells_pair = det.detect_lexical_tells(curr_p, prev_p)
    assert "duplicate_adjacent_verb:pair" not in tells_pair

    # Genuine verb duplication across adjacent paragraphs MUST still be caught
    prev_v = "This distinction anchors the first half of the argument."
    curr_v = "A similar premise anchors the objection in section two."
    tells_verb = det.detect_lexical_tells(curr_v, prev_v)
    assert "duplicate_adjacent_verb:anchor" in tells_verb


def test_compute_echo_overlap():
    p1 = (
        "We introduce a gradient penalty for 2D datasets to improve training stability "
        "and provide a comprehensive evaluation across multiple datasets."
    )
    p2_echo = (
        "In summary, our work focuses on 2D datasets, introduces a gradient penalty, "
        "and provides a comprehensive evaluation across multiple datasets."
    )
    p2_distinct = (
        "Historical accounts of moral luck instead trace how outcomes outside an agent's "
        "control alter ordinary blame practices."
    )
    assert det.compute_echo_overlap(p1, None) == 0.0
    assert det.compute_echo_overlap(p2_echo, p1) > 0.15
    assert det.compute_echo_overlap(p2_distinct, p1) < 0.05


def test_classify_metrics_all_verdicts():
    engine = object.__new__(det.MLXDetectorEngine)
    thresholds = dict(det.DEFAULT_THRESHOLDS)

    # SKIP (too short)
    v, _, _ = engine.classify_metrics(
        {"token_count": 8, "word_count": 6, "ppl": 15.0, "binoculars_score": 1.0, "top10_pct": 70.0, "rank1000plus_pct": 1.0, "sentence_count": 1, "sentence_ppl_std": 0.0},
        thresholds,
    )
    assert v == "SKIP"

    # REJECT_GIBBERISH (purple ceiling)
    v, reasons, risk = engine.classify_metrics(
        {"token_count": 120, "word_count": 90, "ppl": 55.0, "binoculars_score": 1.2, "top10_pct": 55.0, "rank1000plus_pct": 11.2, "sentence_count": 4, "sentence_ppl_std": 15.0},
        thresholds,
    )
    assert v == "REJECT_GIBBERISH" and risk == 100.0 and reasons

    # REJECT_AI (low PPL + high top10)
    v, reasons, risk = engine.classify_metrics(
        {"token_count": 150, "word_count": 110, "ppl": 6.2, "binoculars_score": 0.84, "top10_pct": 90.0, "rank1000plus_pct": 0.5, "sentence_count": 4, "sentence_ppl_std": 2.5},
        thresholds,
    )
    assert v == "REJECT_AI" and risk > 60.0 and len(reasons) >= 2

    # PASS (human academic range)
    v, reasons, risk = engine.classify_metrics(
        {"token_count": 150, "word_count": 110, "ppl": 16.5, "binoculars_score": 1.03, "top10_pct": 74.0, "rank1000plus_pct": 1.8, "sentence_count": 5, "sentence_ppl_std": 9.5},
        thresholds,
    )
    assert v == "PASS" and reasons == [] and risk < 35.0


def test_rank_key_sweet_spot_prefers_natural_pass_over_overcooked_pass():
    thresholds = dict(det.DEFAULT_THRESHOLDS)  # sweet_spot_ppl_max = 28.0

    cand_natural = {
        "path": "natural.txt",
        "overall_verdict": "PASS",
        "cooled": True,
        "document": {"ai_risk_score": 14.0, "ppl": 21.5, "binoculars_score": 1.04},
    }
    cand_overcooked = {
        "path": "overcooked.txt",
        "overall_verdict": "PASS",
        "cooled": True,
        "document": {"ai_risk_score": 2.0, "ppl": 46.0, "binoculars_score": 1.15},
    }
    cand_reject = {
        "path": "still_ai.txt",
        "overall_verdict": "REJECT_AI",
        "cooled": True,
        "document": {"ai_risk_score": 48.0, "ppl": 9.5, "binoculars_score": 0.89},
    }
    cand_gib = {
        "path": "gibberish.txt",
        "overall_verdict": "REJECT_GIBBERISH",
        "cooled": False,
        "document": {"ai_risk_score": 100.0, "ppl": 160.0, "binoculars_score": 1.40},
    }

    ranked = sorted(
        [cand_gib, cand_reject, cand_overcooked, cand_natural],
        key=lambda e: det._rank_key(e, thresholds=thresholds),
    )
    assert [c["path"] for c in ranked] == [
        "natural.txt",
        "overcooked.txt",
        "still_ai.txt",
        "gibberish.txt",
    ]


def test_stylometric_distance_symmetry():
    doc_a = {"ppl": 15.0, "top10_pct": 76.0}
    style_a = {"sentence_len_mean": 24.0, "sentence_len_std": 8.0, "ttr": 0.52}
    base_b = {"ppl": 12.0, "top10_pct": 80.0, "sentence_len_mean": 20.0, "sentence_len_std": 6.5, "ttr": 0.60}

    d_ab = det.compute_stylometric_distance(doc_a, style_a, base_b)
    d_ba = det.compute_stylometric_distance(
        {"ppl": 12.0, "top10_pct": 80.0},
        {"sentence_len_mean": 20.0, "sentence_len_std": 6.5, "ttr": 0.60},
        {"ppl": 15.0, "top10_pct": 76.0, "sentence_len_mean": 24.0, "sentence_len_std": 8.0, "ttr": 0.52},
    )
    assert d_ab["ppl_delta"] == -d_ba["ppl_delta"] == 3.0
    assert d_ab["top10_pct_delta"] == -d_ba["top10_pct_delta"] == -4.0
    assert d_ab["sentence_len_mean"]["delta"] == -d_ba["sentence_len_mean"]["delta"] == 4.0
    assert "vs sample:" in d_ab["summary"]


def test_cli_help_exits_zero():
    proc = subprocess.run(
        [sys.executable, str(DETECTOR_PATH), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "score" in proc.stdout and "compare" in proc.stdout


# ---------------------------------------------------------------------------
# Live MLX & RoBERTa integration tests (run with `-m mlx`)
# ---------------------------------------------------------------------------


@pytest.mark.mlx
def test_live_long_doc_compare_prefix_trimming_and_speed(tmp_path: Path):
    """A 5,000-word document should compare paragraph 35 in O(1) time via prefix capping."""
    base_paras = [
        (
            f"Section {i} examines how experimental design choices shape measurement stability "
            "across repeated field observations in empirical social research. "
            "Rather than relying on a single aggregate proxy, investigators track subgroup variance "
            "and document every coding revision before pooling cohorts. "
            "Earlier archives often lacked consistent metadata, which made direct comparisons fragile "
            "whenever institutions changed their reporting forms mid-decade."
        )
        for i in range(1, 36)
    ]
    # Repeat body ~3x per para to reach ~4,500-5,000 words total
    long_paras = [f"{p} {p} {p}" for p in base_paras]
    doc_path = tmp_path / "long_thesis.md"
    doc_path.write_text("\n\n".join(long_paras), encoding="utf-8")

    cand_path = tmp_path / "cand_last.txt"
    cand_path.write_text(
        "Field researchers rarely trust a single pooled score when administrative records drift "
        "over a decade. Instead, they log each schema change, separate cohorts before aggregating, "
        "and check subgroup variance directly so hidden discontinuities surface early.",
        encoding="utf-8",
    )

    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            sys.executable,
            str(DETECTOR_PATH),
            "compare",
            "--doc",
            str(doc_path),
            "--paragraph",
            "35",
            "--candidates",
            str(cand_path),
            "--max-prefix-tokens",
            "512",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    elapsed = time.perf_counter() - t0
    data = json.loads(proc.stdout)
    assert data["context"]["mode"] == "doc_paragraph"
    assert data["context"]["trimmed"] is True
    assert data["context"]["prefix_tokens"] <= 512
    assert data["timing_seconds"]["scoring"] < 4.0, f"Too slow on long doc: {data['timing_seconds']}"
    assert elapsed < 15.0


@pytest.mark.mlx
def test_live_score_with_roberta_cross_check(tmp_path: Path):
    """Verify `--cross-check` runs both MLX Binoculars and RoBERTa and reports agreement cleanly."""
    sample_ai = tmp_path / "ai_probe.md"
    sample_ai.write_text(
        "Diffusion models have shown great promise in generating high-quality images by reversing "
        "a gradual noise addition process. However, they often struggle with sampling speed and "
        "diversity across complex datasets. Recent work builds on these insights by integrating "
        "adversarial objectives to improve visual quality and training stability.\n\n"
        "Moreover, combining generative adversarial networks with diffusion models allows the system "
        "to generate realistic samples in fewer steps. In this framework, the generator learns to "
        "denoise latent representations while the discriminator distinguishes real samples from "
        "generated ones. This approach demonstrates significant improvements across standard benchmarks.\n\n"
        "In summary, while previous works have explored hybrid generative models, our approach focuses "
        "on improving training stability, sample quality, and evaluation across multiple datasets. "
        "These contributions represent a significant step forward in the field of generative modeling.",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(DETECTOR_PATH),
            "score",
            "--file",
            str(sample_ai),
            "--cross-check",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert data["overall_verdict"] == "REJECT_AI"
    assert data["cross_check"] is not None
    assert data["cross_check"]["classifier_verdict"] == "REJECT_AI"
    assert data["cross_check"]["agreement"] == "both_reject"
    assert data["cross_check"]["document_ai_prob"] >= 0.5
    assert len(data["cross_check"]["paragraphs"]) == 3
