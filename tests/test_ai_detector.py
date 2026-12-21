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


def test_detect_syntax_tells_positive_ai_patterns():
    p1 = (
        "Spanning 700 verses of Hindu scripture, the Bhagavad Gita stages a dialogue between "
        "Arjuna and Krishna. Overwhelmed at the prospect of fighting his own relatives, Arjuna "
        "questions whether warfare can be righteous. Drawing on that analysis, commentators "
        "examine duty closely, insisting that individuals meet their prescribed roles."
    )
    tells_1 = det.detect_lexical_tells(p1)
    assert "syntax_opener_participle:spanning" in tells_1
    assert "syntax_opener_participle:overwhelmed" in tells_1
    assert "syntax_opener_participle:drawing" in tells_1
    assert "syntax_trailing_participle:insisting" in tells_1

    p2 = (
        "Faced with mounting doubts, the prince turns to his charioteer, with Krishna explaining "
        "that the battle is spiritual too. Grounded in self-control, the discipline narrows desire, "
        "with Arjuna embodying the tension between emotion and intellect, placing detachment at the "
        "center of action. Ego-driven desires pull one way; the pursuit of self-realization pulls the other."
    )
    tells_2 = det.detect_lexical_tells(p2)
    assert "syntax_opener_participle:faced" in tells_2
    assert "syntax_opener_participle:grounded" in tells_2
    assert "syntax_with_participle:with krishna explaining" in tells_2
    assert "syntax_with_participle:with arjuna embodying" in tells_2
    assert "syntax_trailing_participle:placing" in tells_2
    assert "syntax_balanced_semicolon" in tells_2


def test_detect_syntax_tells_negative_plain_svo_and_citations():
    plain_academic = (
        "Fighting for justice is difficult when personal loyalties conflict with public duties. "
        "Sampling from the tail produces degenerate text, which degrades fluency in longer passages. "
        "During the trial, participants completed three tasks (Lewis 1981; Ahmed 2014). "
        "Indeed, earlier work documents the same pattern (Fan et al., 2018; Holtzman et al., 2018). "
        "The system runs cleanly, with a growing body of evidence and with the training stability intact. "
        "Their workflow covers planning, creating, and testing new modules. "
        "The committee reviewed all twelve proposals from the regional offices before voting; none passed."
    )
    tells = det.detect_lexical_tells(plain_academic)
    syntax_tells = [t for t in tells if t.startswith("syntax_")]
    assert syntax_tells == [], f"Unexpected syntax false positives: {syntax_tells}"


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


def test_rank_key_cross_check_voting_and_non_cooling_invariant():
    thresholds = dict(det.DEFAULT_THRESHOLDS)  # sweet_spot_ppl_max = 28.0

    cand_both_natural = {
        "path": "both_natural.txt",
        "overall_verdict": "PASS",
        "cooled": True,
        "classifier_ai_prob": 0.12,
        "classifier_verdict": "PASS",
        "agreement": "both_pass",
        "delta_classifier_ai_prob": -0.84,
        "document": {"ai_risk_score": 14.0, "ppl": 21.5, "binoculars_score": 1.04},
    }
    cand_both_overcooked = {
        "path": "both_overcooked.txt",
        "overall_verdict": "PASS",
        "cooled": True,
        "classifier_ai_prob": 0.08,
        "classifier_verdict": "PASS",
        "agreement": "both_pass",
        "delta_classifier_ai_prob": -0.88,
        "document": {"ai_risk_score": 2.0, "ppl": 46.0, "binoculars_score": 1.15},
    }
    cand_mlx_only_lower = {
        "path": "mlx_only_lower.txt",
        "overall_verdict": "PASS",
        "cooled": True,
        "classifier_ai_prob": 0.62,
        "classifier_verdict": "REJECT_AI",
        "agreement": "mlx_only_pass",
        "delta_classifier_ai_prob": -0.34,
        "document": {"ai_risk_score": 8.0, "ppl": 24.0, "binoculars_score": 1.08},
    }
    cand_mlx_only_higher = {
        "path": "mlx_only_higher.txt",
        "overall_verdict": "PASS",
        "cooled": True,
        "classifier_ai_prob": 0.96,
        "classifier_verdict": "REJECT_AI",
        "agreement": "mlx_only_pass",
        "delta_classifier_ai_prob": 0.0,
        "document": {"ai_risk_score": 6.0, "ppl": 25.0, "binoculars_score": 1.09},
    }
    cand_cls_only = {
        "path": "cls_only.txt",
        "overall_verdict": "REJECT_AI",
        "cooled": True,
        "classifier_ai_prob": 0.18,
        "classifier_verdict": "PASS",
        "agreement": "classifier_only_pass",
        "delta_classifier_ai_prob": -0.78,
        "document": {"ai_risk_score": 48.0, "ppl": 9.4, "binoculars_score": 0.88},
    }
    cand_both_reject = {
        "path": "both_reject.txt",
        "overall_verdict": "REJECT_AI",
        "cooled": False,
        "classifier_ai_prob": 0.94,
        "classifier_verdict": "REJECT_AI",
        "agreement": "both_reject",
        "delta_classifier_ai_prob": -0.02,
        "document": {"ai_risk_score": 52.0, "ppl": 8.8, "binoculars_score": 0.85},
    }
    cand_gib = {
        "path": "gibberish.txt",
        "overall_verdict": "REJECT_GIBBERISH",
        "cooled": False,
        "classifier_ai_prob": 0.02,
        "classifier_verdict": "PASS",
        "agreement": "classifier_only_pass",
        "delta_classifier_ai_prob": -0.94,
        "document": {"ai_risk_score": 100.0, "ppl": 165.0, "binoculars_score": 1.40},
    }

    ranked = sorted(
        [
            cand_gib,
            cand_both_reject,
            cand_cls_only,
            cand_mlx_only_higher,
            cand_mlx_only_lower,
            cand_both_overcooked,
            cand_both_natural,
        ],
        key=lambda e: det._rank_key(e, thresholds=thresholds),
    )
    assert [c["path"] for c in ranked] == [
        "both_natural.txt",
        "both_overcooked.txt",
        "mlx_only_lower.txt",
        "mlx_only_higher.txt",
        "cls_only.txt",
        "both_reject.txt",
        "gibberish.txt",
    ]

    # Cooling rules under cross-check: MLX stays PASS (d_risk <= +5.0) + RoBERTa drops >= 0.10 or flips PASS
    assert det._compute_candidate_cooled(
        orig_verdict="PASS",
        cand_verdict="PASS",
        d_risk=3.5,
        d_ppl=-1.0,
        d_top10=1.0,
        d_bino=-0.01,
        orig_cls_verdict="REJECT_AI",
        cand_cls_verdict="PASS",
        d_cls_prob=-0.45,
    ) is True
    assert det._compute_candidate_cooled(
        orig_verdict="PASS",
        cand_verdict="PASS",
        d_risk=4.0,
        d_ppl=0.0,
        d_top10=0.0,
        d_bino=0.0,
        orig_cls_verdict="REJECT_AI",
        cand_cls_verdict="REJECT_AI",
        d_cls_prob=-0.12,
    ) is True
    # Exceeding d_risk > +5.0 must NOT count as cooled
    assert det._compute_candidate_cooled(
        orig_verdict="PASS",
        cand_verdict="PASS",
        d_risk=6.5,
        d_ppl=-2.0,
        d_top10=2.0,
        d_bino=-0.02,
        orig_cls_verdict="REJECT_AI",
        cand_cls_verdict="PASS",
        d_cls_prob=-0.60,
    ) is False
    # Regressing from both_pass to mlx_only_pass must NOT count as cooled
    assert det._compute_candidate_cooled(
        orig_verdict="PASS",
        cand_verdict="PASS",
        d_risk=-5.0,
        d_ppl=4.0,
        d_top10=-2.0,
        d_bino=0.05,
        orig_cls_verdict="PASS",
        cand_cls_verdict="REJECT_AI",
        d_cls_prob=0.55,
    ) is False
    # Regression: material RoBERTa regression (d_cls > +0.05 while still REJECT_AI)
    # must NOT count as cooled even if MLX metrics cooled slightly (mlx_only_pass -> worse mlx_only_pass)
    assert det._compute_candidate_cooled(
        orig_verdict="PASS",
        cand_verdict="PASS",
        d_risk=-1.4,
        d_ppl=5.0,
        d_top10=-2.5,
        d_bino=0.04,
        orig_cls_verdict="REJECT_AI",
        cand_cls_verdict="REJECT_AI",
        d_cls_prob=0.4590,
    ) is False
    # Tiny RoBERTa jitter (<= +0.05) when MLX flips REJECT_AI -> PASS is still allowed to cool
    assert det._compute_candidate_cooled(
        orig_verdict="REJECT_AI",
        cand_verdict="PASS",
        d_risk=-45.0,
        d_ppl=10.0,
        d_top10=-8.0,
        d_bino=0.14,
        orig_cls_verdict="REJECT_AI",
        cand_cls_verdict="REJECT_AI",
        d_cls_prob=0.02,
    ) is True
    # Flipping classifier_only_pass -> mlx_only_pass (RoBERTa PASS -> REJECT_AI) must NOT cool
    assert det._compute_candidate_cooled(
        orig_verdict="REJECT_AI",
        cand_verdict="PASS",
        d_risk=-35.0,
        d_ppl=8.0,
        d_top10=-5.0,
        d_bino=0.10,
        orig_cls_verdict="PASS",
        cand_cls_verdict="REJECT_AI",
        d_cls_prob=0.40,
    ) is False

    # Strict non-cooling invariant: when no candidate cools, recommended_candidate and verdict MUST be None
    non_cooling_rank = sorted(
        [
            {**cand_mlx_only_higher, "cooled": False},
            cand_both_reject,
        ],
        key=lambda e: det._rank_key(e, thresholds=thresholds),
    )
    rec_path, rec_verdict, top_cooled = det._select_recommended_candidate(non_cooling_rank)
    assert top_cooled is False
    assert rec_path is None
    assert rec_verdict is None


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

    proc_cmp = subprocess.run(
        [sys.executable, str(DETECTOR_PATH), "compare", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_cmp.returncode == 0
    assert "--cross-check" in proc_cmp.stdout
    assert "--classifier-model" in proc_cmp.stdout
    assert "--classifier-threshold" in proc_cmp.stdout


def test_load_pangram_api_key_env_dotenv_and_missing(tmp_path: Path, monkeypatch):
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text("# comment\nexport PANGRAM_API_KEY='test-dotenv-val'\n", encoding="utf-8")

    # Env takes precedence over dotenv
    monkeypatch.setenv("PANGRAM_API_KEY", "test-env-val")
    assert det.load_pangram_api_key(env_path=dotenv_file) == "test-env-val"

    # Fallback to dotenv when env unset
    monkeypatch.delenv("PANGRAM_API_KEY", raising=False)
    assert det.load_pangram_api_key(env_path=dotenv_file) == "test-dotenv-val"

    # Missing both env and dotenv raises clear RuntimeError
    missing_env = tmp_path / "missing.env"
    with pytest.raises(RuntimeError, match="PANGRAM_API_KEY"):
        det.load_pangram_api_key(env_path=missing_env)


def test_run_pangram_check_mocked_polling_and_errors(tmp_path: Path, monkeypatch):
    import io

    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text('PANGRAM_API_KEY="mock-unit-key"\n', encoding="utf-8")
    monkeypatch.delenv("PANGRAM_API_KEY", raising=False)

    calls = []

    class _FakeResp:
        def __init__(self, payload: dict):
            self._body = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    responses = [
        {"task_id": "task-123", "stage": "STAGE_PENDING"},
        {"task_id": "task-123", "stage": "STAGE_PENDING"},
        {
            "task_id": "task-123",
            "stage": "STAGE_SUCCESS",
            "result": {
                "headline": "Fully Human Written",
                "prediction": "Human",
                "fraction_ai": 0.02,
                "fraction_ai_assisted": 0.05,
                "fraction_human": 0.93,
                "windows": [{"text": "Sample window", "label": "human"}],
                "version": "v3",
            },
        },
    ]

    def fake_urlopen(req, timeout=30):
        calls.append(
            {
                "url": req.full_url,
                "method": req.get_method(),
                "headers": {k.lower(): v for k, v in req.header_items()},
                "data": json.loads(req.data.decode("utf-8")) if req.data else None,
            }
        )
        return _FakeResp(responses.pop(0))

    monkeypatch.setattr(det.urllib.request, "urlopen", fake_urlopen)
    out = det.run_pangram_check(
        "Short synthetic prose sample.",
        model="default",
        env_path=dotenv_file,
        poll_interval=0.0,
    )
    assert len(calls) == 3
    assert calls[0]["method"] == "POST"
    assert calls[0]["url"] == "https://text.external-api.pangram.com/task"
    assert calls[0]["headers"]["x-api-key"] == "mock-unit-key"
    assert calls[0]["data"] == {
        "text": "Short synthetic prose sample.",
        "model": "default",
        "public_dashboard_link": False,
    }
    assert calls[1]["method"] == "GET"
    assert calls[1]["url"] == "https://text.external-api.pangram.com/task/task-123"
    assert out == {
        "headline": "Fully Human Written",
        "prediction": "Human",
        "fraction_ai": 0.02,
        "fraction_ai_assisted": 0.05,
        "fraction_human": 0.93,
        "windows": [{"text": "Sample window", "label": "human"}],
        "version": "v3",
    }
    assert "mock-unit-key" not in json.dumps(out)

    # STAGE_FAILED raises RuntimeError
    fail_responses = [
        {"task_id": "task-fail", "stage": "STAGE_PENDING"},
        {"task_id": "task-fail", "stage": "STAGE_FAILED", "error": "bad input"},
    ]
    monkeypatch.setattr(det.urllib.request, "urlopen", lambda req, timeout=30: _FakeResp(fail_responses.pop(0)))
    with pytest.raises(RuntimeError, match="bad input"):
        det.run_pangram_check("Sample.", env_path=dotenv_file, poll_interval=0.0)


def test_cli_score_pangram_flag_mocked_and_default_none(tmp_path: Path, monkeypatch, capsys):
    doc_path = tmp_path / "doc.md"
    doc_path.write_text("Synthetic test paragraph with enough words to score cleanly.", encoding="utf-8")

    class _StubEngine:
        def __init__(self, *args, **kwargs):
            self.preset = "fast"
            self.performer_model_id = "stub-perf"
            self.observer_model_id = "stub-obs"
            self.single_model = False
            self.load_seconds = 0.01

        def analyze_text(self, text, **kwargs):
            return {
                "models": {"preset": "fast", "performer": "stub-perf", "observer": "stub-obs", "mode": "binoculars_dual"},
                "timing_seconds": {"model_load": 0.01, "scoring": 0.01},
                "thresholds": dict(det.DEFAULT_THRESHOLDS),
                "overall_verdict": "PASS",
                "needs_rewrite": False,
                "hot_paragraphs": [],
                "flagged_ai_paragraphs": [],
                "flagged_gibberish_paragraphs": [],
                "flagged_windows": [],
                "worst_binoculars_score": 1.01,
                "document": {
                    "verdict": "PASS",
                    "reasons": [],
                    "ai_risk_score": 12.0,
                    "predictability_risk": 12.0,
                    "ai_revised_risk": 8.0,
                    "sweet_spot_warning": False,
                    "word_count": 10,
                    "token_count": 12,
                    "binoculars_score": 1.01,
                    "fast_detect_z": -0.5,
                    "self_curvature_z": -0.4,
                    "ppl": 18.0,
                    "base_ppl": 17.5,
                    "log_ppl": 2.89,
                    "cross_entropy": 2.86,
                    "top10_pct": 70.0,
                    "rank11_100_pct": 20.0,
                    "rank101_1000_pct": 9.0,
                    "rank1000plus_pct": 1.0,
                    "sentence_count": 1,
                    "sentence_nll_std": 0.0,
                    "sentence_ppl_std": 0.0,
                    "hot_sentences": [],
                    "longest_top10_runs": [],
                    "stylometrics": det._zero_stylometrics(),
                },
                "paragraphs": [],
                "sliding_windows": [],
            }

    monkeypatch.setattr(det, "MLXDetectorEngine", _StubEngine)
    monkeypatch.setattr(
        det,
        "run_pangram_check",
        lambda text, model="default": {
            "headline": "Human",
            "prediction": "Human",
            "fraction_ai": 0.0,
            "fraction_ai_assisted": 0.0,
            "fraction_human": 1.0,
            "windows": [],
            "version": model,
        },
    )

    # Default (no --pangram) => report["pangram"] is None
    assert det.main(["score", "--file", str(doc_path), "--json"]) == 0
    out_off = json.loads(capsys.readouterr().out)
    assert out_off["pangram"] is None

    # With --pangram --pangram-model v3 => report["pangram"] populated
    assert det.main(["score", "--file", str(doc_path), "--pangram", "--pangram-model", "v3", "--json"]) == 0
    out_on = json.loads(capsys.readouterr().out)
    assert out_on["pangram"]["prediction"] == "Human"
    assert out_on["pangram"]["version"] == "v3"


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


@pytest.mark.mlx
def test_live_compare_with_roberta_cross_check(tmp_path: Path):
    """Verify `compare --cross-check --json` runs joint MLX + RoBERTa voting in one load."""
    orig = tmp_path / "orig.txt"
    orig.write_text(
        "Moreover, the philosophical dialogue in the Bhagavad Gita explores the human condition, "
        "particularly the nature of desire, attachment, and the search for ultimate truth. "
        "Arjuna represents the human dilemma of being torn between emotions and intellect. "
        "Krishna advises him to control his desires and surrender to the divine will, emphasizing "
        "the importance of self-control and detachment. This discussion delves into the nature of "
        "human existence, highlighting the eternal struggle between the ego-driven desires and "
        "the pursuit of self-realization.",
        encoding="utf-8",
    )
    cand_ai_ish = tmp_path / "cand_ai_ish.txt"
    cand_ai_ish.write_text(
        "Furthermore, the philosophical dialogue in the Bhagavad Gita examines the human condition, "
        "especially desire, attachment, and the search for ultimate truth. Arjuna embodies the "
        "human dilemma of being caught between emotion and intellect. Krishna counsels him to "
        "master his desires and surrender to divine will, underscoring self-control and detachment.",
        encoding="utf-8",
    )
    cand_plain = tmp_path / "cand_plain.txt"
    cand_plain.write_text(
        "The Gita also treats Arjuna's hesitation as a wider problem about human desire and "
        "attachment. He cannot easily square his immediate feelings with what reason seems to ask "
        "of him. Krishna's answer is blunt: curb appetite, give up the wish to steer events by ego "
        "alone, and accept divine order. Self-knowledge, on this account, starts only after personal "
        "cravings stop running the show.",
        encoding="utf-8",
    )

    # 1. With --cross-check
    proc = subprocess.run(
        [
            sys.executable,
            str(DETECTOR_PATH),
            "compare",
            "--orig",
            str(orig),
            "--candidates",
            str(cand_ai_ish),
            str(cand_plain),
            "--cross-check",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    ccm = data["cross_check_meta"]
    assert ccm is not None
    assert set(ccm.keys()) == {"classifier_model", "device", "threshold", "load_seconds", "scoring_seconds"}
    assert ccm["scoring_seconds"] < 5.0

    orig_obj = data["original"]
    for key in ("classifier_ai_prob", "classifier_verdict", "agreement", "delta_classifier_ai_prob"):
        assert key in orig_obj
    assert orig_obj["delta_classifier_ai_prob"] == 0.0
    assert orig_obj["classifier_verdict"] == "REJECT_AI"

    assert len(data["ranking"]) == 2
    for entry in data["ranking"]:
        for key in ("classifier_ai_prob", "classifier_verdict", "agreement", "delta_classifier_ai_prob"):
            assert key in entry
        assert entry["agreement"] in ("both_pass", "mlx_only_pass", "classifier_only_pass", "both_reject")

    if data["cooled"]:
        assert data["recommended_candidate"] == data["ranking"][0]["path"]
        assert data["recommended_verdict"] == data["ranking"][0]["overall_verdict"]
    else:
        assert data["recommended_candidate"] is None
        assert data["recommended_verdict"] is None

    # Plain human-style rewrite should outrank the lightly paraphrased AI clone
    assert data["ranking"][0]["path"] == str(cand_plain)

    # 2. Backward compatibility check without --cross-check
    proc_plain = subprocess.run(
        [
            sys.executable,
            str(DETECTOR_PATH),
            "compare",
            "--orig",
            str(orig),
            "--candidates",
            str(cand_plain),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    plain_data = json.loads(proc_plain.stdout)
    assert plain_data["cross_check_meta"] is None
    assert "classifier_ai_prob" not in plain_data["original"]
    assert "classifier_ai_prob" not in plain_data["ranking"][0]


def test_split_paragraphs_skips_references_section():
    """Verify APA/MLA entries under `## References` are excluded from prose scoring."""
    doc = (
        "# Sample Title\n\n"
        "This opening paragraph makes a straightforward empirical claim about memory retrieval.\n\n"
        "## References\n\n"
        "Smith, J. (2019). Memory retrieval in adults. *Journal of Psychology, 12*(3), 10-25.\n\n"
        "Lee, K. (2021). Source attribution errors. *Cognitive Science, 45*(1), 100-120.\n\n"
        "## Appendix\n\n"
        "This appendix paragraph should resume being treated as prose."
    )
    paras = det.split_paragraphs(doc)
    by_preview = {p.text[:18]: p.is_prose for p in paras}
    assert by_preview["# Sample Title"] is False
    assert by_preview["This opening parag"] is True
    assert by_preview["## References"] is False
    assert by_preview["Smith, J. (2019). "] is False
    assert by_preview["Lee, K. (2021). So"] is False
    assert by_preview["## Appendix"] is False
    assert by_preview["This appendix para"] is True


def test_turnitin_calibrated_tells_and_human_zero_fp():
    """Verify v0.4 Turnitin-calibrated tells catch AI-revised tropes without false positives on plain prose."""
    ai_revised_para = (
        "Can formal benchmarks separate genuine reasoning from surface recall without human judgment? "
        "This debunking-proof, conflict-free framing shuts that door and closes off ordinary objections. "
        "Take standard evaluation: benchmarks carve up easy tasks while missing real failure modes. "
        "Reliable generalization requires grounded causal models, not surface pattern matching alone."
    )
    tells = det.detect_lexical_tells(ai_revised_para)
    assert "turnitin_rhetorical_opener" in tells
    assert "turnitin_coined_hyphen:debunking-proof" in tells
    assert "turnitin_coined_hyphen:conflict-free" in tells
    assert any(t.startswith("turnitin_metaphor:shuts that door") for t in tells)
    assert "turnitin_appositive_colon" in tells
    assert "turnitin_epigram_antithesis" in tells

    plain_human_para = (
        "Standard benchmarks often fail to separate genuine reasoning from memorized patterns. "
        "If a model answers correctly only because similar examples appeared during training, "
        "the test score overstates what it can actually do. An evidence-based audit therefore "
        "needs new test items that vary the underlying structure of the problem. "
        "Even then, strong results on one task do not settle whether the system generalizes broadly."
    )
    human_tells = [t for t in det.detect_lexical_tells(plain_human_para) if t.startswith("turnitin_")]
    assert human_tells == []


def test_rank_key_blocks_mlx_goodharting_with_turnitin_tells():
    """Verify `_rank_key` prefers clean in-sweet-spot human prose over over-cooked tell-heavy prose."""
    clean_cand = {
        "overall_verdict": "PASS",
        "cooled": True,
        "document": {"ai_risk_score": 4.0, "ppl": 21.0, "binoculars_score": 0.96},
        "paragraphs": [{"is_prose": True, "lexical_tells": []}],
    }
    overcooked_tell_cand = {
        "overall_verdict": "PASS",
        "cooled": True,
        "document": {"ai_risk_score": 0.0, "ppl": 38.0, "binoculars_score": 1.05},
        "paragraphs": [
            {
                "is_prose": True,
                "lexical_tells": [
                    "turnitin_rhetorical_opener",
                    "turnitin_coined_hyphen:debunking-proof",
                    "turnitin_overcooked_compression",
                ],
            }
        ],
    }
    assert det._rank_key(clean_cand) < det._rank_key(overcooked_tell_cand)



# ---------------------------------------------------------------------------
# v0.5.0 unit & regression tests (zero-model)
# ---------------------------------------------------------------------------


def test_split_sentences_quote_citation_and_paragraph_scoped_reset():
    # Quote ending with ! or ? followed by closing quote + parenthetical citation must NOT create a 2-word fragment
    text = (
        "The speaker shouted, “Stop running that calibration test right now!” (p. 88). "
        "Another observer asked, “Why?” (Smith, 2020, p. 14). "
        "“First claim! Second question?” she remarked. Final declarative sentence."
    )
    sents = det.split_sentences(text)
    assert len(sents) == 4
    assert sents[0].text.endswith("(p. 88).")
    assert sents[1].text.endswith("(Smith, 2020, p. 14).")
    assert sents[2].text == "“First claim! Second question?” she remarked."
    assert sents[3].text == "Final declarative sentence."
    for s in sents:
        assert text[s.start_char : s.end_char] == s.text

    # Unmatched quote in paragraph 1 must reset at paragraph boundary and never collapse paragraph 2
    multi = (
        "The witness wrote, “Unclosed quote inside paragraph one! Still one chunk.\n\n"
        "Paragraph two opens cleanly. A second sentence follows here."
    )
    multi_sents = det.split_sentences(multi)
    assert any(s.text == "Paragraph two opens cleanly." for s in multi_sents)
    assert any(s.text == "A second sentence follows here." for s in multi_sents)
    for s in multi_sents:
        assert multi[s.start_char : s.end_char] == s.text


def test_compute_ai_revised_metrics_zero_token_guard_and_citation_stripper():
    # Zero-token guard: 100% quoted + cited text yields safe zero/neutral metrics
    quote_only = "“Only quoted material appears inside this entire block.” (Smith, 2020, p. 12)."
    res_zero = det.compute_ai_revised_metrics(quote_only)
    assert res_zero["ai_revised_risk"] == 0.0
    assert all(v == 0.0 for v in res_zero["stylometrics"].values())

    # Narrow citation stripper keeps substantive parentheticals while removing citations
    mixed = "This distinction holds (in the narrow operational sense) across trials (Smith, 2020, §3a, note 9, cf. p. 14)."
    stripped = det._strip_citations_and_quotes(mixed)
    assert "narrow operational sense" in stripped
    assert "2020" not in stripped and "§3a" not in stripped

    # Compressed AI-revised synthetic prose with jagged rare tokens should score high ai_revised_risk (>= 62.0)
    compressed_ai = (
        "Counting every behavioral indicator overlooks internal calibration, whereas structural decomposition "
        "yields veridicality-blind benchmarks, conflict-free pipelines, and domain-ready baselines. "
        "Adding secondary encoders stabilizes representation geometry, rather than preserving brittle heuristics. "
        "Rigorous optimization guarantees robustness, speed, and interpretability across heterogeneous benchmarks."
    )
    res_ai = det.compute_ai_revised_metrics(
        compressed_ai,
        span_metrics={"rank1000plus_pct": 3.8, "ppl": 34.0},
    )
    assert res_ai["ai_revised_risk"] >= 62.0
    assert res_ai["stylometrics"]["hyphen_per_sent"] > 0.5
    assert res_ai["stylometrics"]["bin_contrast_per_sent"] > 0.0
    assert res_ai["stylometrics"]["triad_per_sent"] > 0.0

    # Natural plain student-style prose should score low ai_revised_risk (< 35.0)
    natural_human = (
        "I think this model still misses a basic point about how people read noisy charts. "
        "When you look at a short summary, you can usually tell whether the numbers match what the table says, "
        "even if the wording is a bit rough. That does not mean the method is useless, though it does mean "
        "we should check the raw counts before we trust the label."
    )
    res_human = det.compute_ai_revised_metrics(
        natural_human,
        span_metrics={"rank1000plus_pct": 0.9, "ppl": 18.5},
    )
    assert res_human["ai_revised_risk"] < 35.0
    assert res_human["stylometrics"]["func_ratio"] > 0.38
    assert res_human["stylometrics"]["pron_opener_rate"] >= 0.25

    # Clamped --sample prior shifting respects anti-abuse bounds
    extreme_low_sample = {"func_ratio": 0.15, "aux_ratio": 0.01, "mean_word_len": 7.5, "consec_long_ratio": 0.40, "pron_opener_rate": 0.0}
    priors_low = det.resolve_ai_revised_priors(sample_style=extreme_low_sample)
    assert priors_low["f_ref"] == 0.34
    assert priors_low["a_ref"] == 0.04
    assert priors_low["w_ref"] == 5.6
    assert priors_low["c_ref"] == 0.18
    assert priors_low["p_ref"] == 0.10


def test_detect_lexical_tells_v05_new_tags_and_negative():
    ai_para = (
        "Counting every sparse anomaly misses structural drift, rather than isolating signal variance. "
        "Modular pipelines deliver clarity, throughput, and reproducibility across diverse evaluation suites. "
        "Abstract statistical representations systematically prioritize compact syntactic compression over ordinary prose."
    )
    tells = det.detect_lexical_tells(ai_para)
    assert "turnitin_binary_contrast" in tells
    assert "turnitin_rule_of_three" in tells
    assert "turnitin_gerund_subject" in tells
    assert "turnitin_func_deficit" in tells

    plain_human = (
        "We tested three simple baselines on the archive last week. "
        "Each one gave us a slightly different error rate, so we kept the raw logs for comparison. "
        "If a rule fails on plain examples, it probably needs a clearer threshold."
    )
    human_tells = [t for t in det.detect_lexical_tells(plain_human) if t.startswith("turnitin_")]
    assert human_tells == []


def test_split_sentences_note_abbreviation_does_not_split():
    text = "Earlier accounts record this boundary (Smith, 2011, n. 9). Next sentence follows cleanly."
    sents = det.split_sentences(text)
    assert len(sents) == 2
    assert sents[0].text == "Earlier accounts record this boundary (Smith, 2011, n. 9)."
    assert sents[1].text == "Next sentence follows cleanly."
    for s in sents:
        assert text[s.start_char : s.end_char] == s.text


def test_classify_metrics_two_axis_and_backward_compat():
    engine = object.__new__(det.MLXDetectorEngine)
    thresholds = dict(det.DEFAULT_THRESHOLDS)

    # Goodharted prose: high PPL & Binoculars, yet high ai_revised_risk >= 62.0 -> REJECT_AI
    v, reasons, risk = engine.classify_metrics(
        {
            "token_count": 140,
            "word_count": 100,
            "ppl": 36.0,
            "binoculars_score": 1.09,
            "top10_pct": 65.0,
            "rank1000plus_pct": 3.5,
            "sentence_count": 4,
            "sentence_ppl_std": 11.0,
            "ai_revised_risk": 68.5,
        },
        thresholds,
    )
    assert v == "REJECT_AI"
    assert risk == 68.5
    assert any("ai_revised_risk=" in r for r in reasons)

    # Synthetic dict with ppl=None and omitted binoculars_score must not raise TypeError/KeyError
    v_none, reasons_none, risk_none = engine.classify_metrics(
        {
            "token_count": 40,
            "word_count": 30,
            "ppl": None,
            "top10_pct": 60.0,
            "rank1000plus_pct": 1.0,
            "sentence_count": 2,
            "sentence_ppl_std": None,
        },
        thresholds,
    )
    assert v_none == "PASS" and reasons_none == [] and risk_none == 0.0

    v_none_ai, reasons_none_ai, risk_none_ai = engine.classify_metrics(
        {
            "token_count": 40,
            "word_count": 30,
            "ppl": None,
            "top10_pct": 60.0,
            "rank1000plus_pct": 1.0,
            "sentence_count": 2,
            "sentence_ppl_std": None,
            "ai_revised_risk": 70.0,
        },
        thresholds,
    )
    assert v_none_ai == "REJECT_AI" and risk_none_ai == 70.0 and any("ai_revised_risk=" in r for r in reasons_none_ai)


def test_span_metrics_curvature_guards():
    import numpy as np

    engine = object.__new__(det.MLXDetectorEngine)
    engine.single_model = False

    text = "alpha beta gamma delta epsilon"
    token_ids = [1, 2, 3, 4, 5]
    offsets = [(0, 5), (6, 10), (11, 16), (17, 22), (23, 30)]

    # 4 scored tokens, exact analytical curvature check
    arrays_ok = {
        "nll_perf": np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
        "nll_obs": np.array([1.2, 1.2, 1.2, 1.2], dtype=np.float32),
        "xppl": np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float32),
        "var_obs": np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
        "mu_perf": np.array([-1.5, -1.5, -1.5, -1.5], dtype=np.float32),
        "var_perf": np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32),
        "ranks": np.array([0, 1, 2, 3], dtype=np.int32),
    }
    m_ok = engine._compute_span_metrics(text, token_ids, offsets, arrays_ok, 0, len(text))
    # diff_o = sum(2.0 - 1.0) = 4.0, sqrt(sum(1.0)) = 2.0 => z = 2.0
    assert m_ok["fast_detect_z"] == 2.0
    # diff_p = sum(-1.0 - (-1.5)) = 2.0, sqrt(sum(0.25)) = 1.0 => z = 2.0
    assert m_ok["self_curvature_z"] == 2.0

    # Zero-variance guard (var <= 1e-9 => None)
    arrays_zero_var = dict(arrays_ok)
    arrays_zero_var["var_obs"] = np.zeros(4, dtype=np.float32)
    arrays_zero_var["var_perf"] = np.zeros(4, dtype=np.float32)
    m_zv = engine._compute_span_metrics(text, token_ids, offsets, arrays_zero_var, 0, len(text))
    assert m_zv["fast_detect_z"] is None
    assert m_zv["self_curvature_z"] is None

    # token_count < 4 guard => None
    m_short = engine._compute_span_metrics(text, token_ids, offsets, arrays_ok, 6, 22)
    assert m_short["token_count"] == 3
    assert m_short["fast_detect_z"] is None
    assert m_short["self_curvature_z"] is None

    # single_model mode => fast_detect_z is None while self_curvature_z remains valid
    engine.single_model = True
    m_single = engine._compute_span_metrics(text, token_ids, offsets, arrays_ok, 0, len(text))
    assert m_single["fast_detect_z"] is None
    assert m_single["self_curvature_z"] == 2.0


def test_load_calibration_file_and_sample_precedence(tmp_path: Path):
    cal_file = tmp_path / "cal.json"
    cal_file.write_text(
        json.dumps(
            {
                "thresholds": {"max_ai_revised_risk": 58.0, "sweet_spot_ppl_max": 26.0},
                "priors": {"f_ref": 0.42, "hyph_ref": 0.08},
            }
        ),
        encoding="utf-8",
    )
    t_over, p_over = det.load_calibration_file(str(cal_file))
    assert t_over["max_ai_revised_risk"] == 58.0
    assert p_over["f_ref"] == 0.42
    assert p_over["hyph_ref"] == 0.08
    # Precedence: calibration-file -> bounded sample shift
    resolved = det.resolve_ai_revised_priors(priors=p_over, sample_style={"func_ratio": 0.39})
    assert resolved["f_ref"] == 0.39
    assert resolved["hyph_ref"] == 0.08


def test_sample_fpr_sanity_guard_rank_key_and_cooled():
    assert det._effective_cross_check_agreement("mlx_only_pass", True) == "both_pass_trusted"
    assert det._effective_cross_check_agreement("mlx_only_pass", False) == "mlx_only_pass"
    assert det._effective_cross_check_agreement("both_pass", True) == "both_pass"

    # When sample_fpr_warning=True, classifier regression must NOT veto MLX cooling
    assert (
        det._compute_candidate_cooled(
            orig_verdict="REJECT_AI",
            cand_verdict="PASS",
            d_risk=-30.0,
            d_ppl=6.0,
            d_top10=-5.0,
            d_bino=0.10,
            orig_cls_verdict="PASS",
            cand_cls_verdict="REJECT_AI",
            d_cls_prob=0.50,
            sample_fpr_warning=True,
        )
        is True
    )

    # When sample_fpr_warning=True, mlx_only_pass with better MLX/style outranks worse both_pass
    cand_mlx_aligned = {
        "path": "aligned.txt",
        "overall_verdict": "PASS",
        "cooled": True,
        "classifier_ai_prob": 0.95,
        "classifier_verdict": "REJECT_AI",
        "agreement": "mlx_only_pass",
        "document": {"ai_risk_score": 10.0, "ai_revised_risk": 12.0, "ppl": 20.0, "binoculars_score": 1.02},
    }
    cand_cls_pass_worse = {
        "path": "worse.txt",
        "overall_verdict": "PASS",
        "cooled": True,
        "classifier_ai_prob": 0.10,
        "classifier_verdict": "PASS",
        "agreement": "both_pass",
        "document": {"ai_risk_score": 18.0, "ai_revised_risk": 22.0, "ppl": 34.0, "binoculars_score": 0.98},
    }
    ranked_guarded = sorted(
        [cand_cls_pass_worse, cand_mlx_aligned],
        key=lambda e: det._rank_key(e, sample_fpr_warning=True),
    )
    assert [c["path"] for c in ranked_guarded] == ["aligned.txt", "worse.txt"]


def test_stylometric_distance_expanded_fields():
    target_doc = {
        "ppl": 18.0,
        "top10_pct": 74.0,
        "stylometrics": {
            "func_ratio": 0.41,
            "aux_ratio": 0.06,
            "mean_word_len": 5.1,
            "consec_long_ratio": 0.13,
            "hyphen_per_sent": 0.05,
            "pron_opener_rate": 0.20,
            "sent_len_cv": 0.42,
        },
    }
    sample_base = {
        "ppl": 17.0,
        "top10_pct": 75.0,
        "sentence_len_mean": 21.0,
        "sentence_len_std": 8.0,
        "ttr": 0.55,
        "stylometrics": {
            "func_ratio": 0.43,
            "aux_ratio": 0.07,
            "mean_word_len": 5.0,
            "consec_long_ratio": 0.12,
            "hyphen_per_sent": 0.02,
            "pron_opener_rate": 0.22,
            "sent_len_cv": 0.45,
        },
    }
    dist = det.compute_stylometric_distance(
        target_doc,
        {"sentence_len_mean": 20.0, "sentence_len_std": 7.5, "ttr": 0.56},
        sample_base,
    )
    assert dist["func_ratio"]["delta"] == -0.02
    assert dist["aux_ratio"]["delta"] == -0.01
    assert dist["sent_len_cv"]["delta"] == -0.03
    assert "func " in dist["summary"]


# ---------------------------------------------------------------------------
# v0.5.0 live MLX, Desklib, multi-model ensemble & FPR guard tests
# ---------------------------------------------------------------------------


@pytest.mark.mlx
def test_live_score_v05_curvature_stylometrics_and_calibration_file(tmp_path: Path):
    doc_path = tmp_path / "doc.md"
    doc_path.write_text(
        "Empirical studies in cognitive science often rely on behavioral proxies when direct measurement is impractical. "
        "Because these proxies vary across tasks, researchers compare multiple conditions before drawing broad conclusions. "
        "If a single indicator diverges from the rest, we usually treat that mismatch as a clue about task framing.\n\n"
        "In a second set of trials, observers rated short visual patterns under mild time pressure. "
        "They made more errors on crowded displays, yet their confidence remained surprisingly steady across blocks. "
        "That gap suggests response bias can shift independently of underlying perceptual sensitivity.",
        encoding="utf-8",
    )
    sample_path = tmp_path / "sample.md"
    sample_path.write_text(
        "I noticed early on that small changes in wording can change how people answer survey questions. "
        "When a prompt sounds formal, respondents tend to pick safer middle options rather than extreme ratings. "
        "We saw the same pattern in two pilot groups last spring, even after shuffling the item order.",
        encoding="utf-8",
    )
    cal_path = tmp_path / "cal.json"
    cal_path.write_text(json.dumps({"thresholds": {"max_ai_revised_risk": 62.0}}), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            str(DETECTOR_PATH),
            "score",
            "--file",
            str(doc_path),
            "--sample",
            str(sample_path),
            "--calibration-file",
            str(cal_path),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert isinstance(data["document"]["fast_detect_z"], float)
    assert isinstance(data["document"]["self_curvature_z"], float)
    assert "ai_revised_risk" in data["document"]
    assert "predictability_risk" in data["document"]
    assert "func_ratio" in data["document"]["stylometrics"]
    assert "func_ratio" in data["stylometric_distance"]
    assert isinstance(data["flagged_windows"], list)
    for p in data["paragraphs"]:
        if p["is_prose"]:
            assert "stylometrics" in p and "ai_revised_risk" in p
            assert isinstance(p["fast_detect_z"], float)

    # --single-model must emit fast_detect_z = None
    proc_single = subprocess.run(
        [
            sys.executable,
            str(DETECTOR_PATH),
            "score",
            "--file",
            str(doc_path),
            "--single-model",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    single_data = json.loads(proc_single.stdout)
    assert single_data["document"]["fast_detect_z"] is None


@pytest.mark.mlx
def test_live_desklib_and_ensemble_cross_check_and_sample_fpr_guard(tmp_path: Path):
    doc_path = tmp_path / "essay.md"
    doc_path.write_text(
        "We compared two simple forecasting rules on weekly traffic counts from six campus libraries. "
        "The moving average worked well during normal term weeks, while a seasonal baseline tracked exam periods better. "
        "Neither rule needed heavy tuning once we cleaned out holiday closures from the historical log.",
        encoding="utf-8",
    )
    cand_path = tmp_path / "cand.txt"
    cand_path.write_text(
        "We tested two simple forecasting rules on weekly library visitor counts across six buildings. "
        "A short moving average tracked regular term weeks well, though a seasonal rule handled exam spikes better. "
        "Once we removed holiday closures from the log, both rules stayed accurate without extra tuning.",
        encoding="utf-8",
    )
    sample_path = tmp_path / "sample.md"
    sample_path.write_text(
        "I ran the same script on last semester's log files and found three missing weeks in October. "
        "After we patched those gaps, the weekly curve looked smooth enough to compare across buildings.",
        encoding="utf-8",
    )

    ensemble_models = "fakespot-ai/roberta-base-ai-text-detection-v1,desklib/ai-text-detector-v1.01"
    # Threshold 0.01 forces sample_fpr_warning=True deterministically to verify the guard path end-to-end
    proc_score = subprocess.run(
        [
            sys.executable,
            str(DETECTOR_PATH),
            "score",
            "--file",
            str(doc_path),
            "--sample",
            str(sample_path),
            "--cross-check",
            "--classifier-model",
            ensemble_models,
            "--classifier-threshold",
            "0.01",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    s_data = json.loads(proc_score.stdout)
    cc = s_data["cross_check"]
    assert cc["sample_fpr_warning"] is True
    assert cc["cross_check_trusted"] is False
    assert set(cc["per_model_document"].keys()) == set(ensemble_models.split(","))
    assert set(cc["per_model_sample"].keys()) == set(ensemble_models.split(","))
    if s_data["overall_verdict"] == "PASS":
        assert cc["effective_agreement"] == "both_pass_trusted"

    proc_cmp = subprocess.run(
        [
            sys.executable,
            str(DETECTOR_PATH),
            "compare",
            "--orig",
            str(doc_path),
            "--candidates",
            str(cand_path),
            "--sample",
            str(sample_path),
            "--cross-check",
            "--classifier-model",
            ensemble_models,
            "--classifier-threshold",
            "0.01",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    c_data = json.loads(proc_cmp.stdout)
    assert set(c_data["cross_check_meta"].keys()) == {
        "classifier_model",
        "device",
        "threshold",
        "load_seconds",
        "scoring_seconds",
    }
    sanity = c_data["cross_check_sample_sanity"]
    assert sanity is not None
    assert sanity["sample_fpr_warning"] is True
    assert sanity["cross_check_trusted"] is False
    assert set(sanity["per_model_sample"].keys()) == set(ensemble_models.split(","))
    assert "effective_agreement" in c_data["original"]
    assert "effective_agreement" in c_data["ranking"][0]
# ---------------------------------------------------------------------------
# v0.6.0 unit & regression tests (zero-model)
# ---------------------------------------------------------------------------


def test_v06_new_stylometrics_and_zero_guards():
    expected_keys = {
        "func_ratio",
        "aux_ratio",
        "det_ratio",
        "hedge_ratio",
        "mean_word_len",
        "consec_long_ratio",
        "hyphen_per_sent",
        "pron_opener_rate",
        "sub_opener_rate",
        "sent_len_cv",
        "bin_contrast_per_sent",
        "triad_per_sent",
        "gerund_opener_rate",
        "short4_ratio",
        "nom_ratio",
        "first_person_rate",
        "commas_per_sent",
        "long_sent_ratio",
    }
    zeros = det._zero_stylometrics()
    assert set(zeros.keys()) == expected_keys
    assert all(v == 0.0 for v in zeros.values())

    for empty_like in (
        "",
        "   \n\n  ",
        "# Section Heading\n\n---",
        "“Quoted words, nominalization, and I, me, my, we, our, us.” (Smith, 2020, p. 12).",
    ):
        res = det.compute_ai_revised_metrics(empty_like)
        assert res["ai_revised_risk"] == 0.0
        assert res["pangram_alignment_risk"] == 0.0
        assert res["stylometrics"] == zeros

    # Known synthetic prose with quotes & citations stripped from author stylometrics:
    # 37 author words total: 25 with len <= 4, 3 nominalizations >= 7 chars (abstraction, differences, clarity? no:
    # clarity ends in -ity (len 7), abstraction in -tion (11), differences in -ences (11); nation is len 6 -> excluded),
    # 5 first-person tokens (I, my, we, Our, we), 3 commas across 2 sentences, and 1 of 2 prose sentences >= 30 words.
    sample = (
        "I reviewed abstraction, differences in my nation, and we saw clarity. "
        "Our team noted one clear pattern when we ran the long check, on each raw log file "
        "from the lab test run yesterday without extra help “quoted nominalization” (Doe, 2021, p. 5)."
    )
    out = det.compute_ai_revised_metrics(sample)
    st = out["stylometrics"]
    assert st["short4_ratio"] == round(25 / 37, 4)
    assert st["nom_ratio"] == round(3 / 37, 4)
    assert st["first_person_rate"] == round(5 / 37, 4)
    assert st["commas_per_sent"] == 1.5
    assert st["long_sent_ratio"] == 0.5


def test_v06_calibration_profiles_and_precedence(tmp_path: Path, monkeypatch, capsys):
    t_def, p_def = det.resolve_calibration_profile("default")
    t_pg, p_pg = det.resolve_calibration_profile("pangram")
    assert t_def["max_ai_revised_risk"] == 62.0
    assert t_def["sweet_spot_ppl_max"] == 28.0
    assert p_def == det.DEFAULT_AI_REVISED_PRIORS

    assert t_pg["max_ai_revised_risk"] == 44.0
    assert t_pg["sweet_spot_ppl_max"] == 25.0
    assert p_pg["s4_ref"] > p_def["s4_ref"]
    assert p_pg["nom_ref"] < p_def["nom_ref"]
    assert p_pg["fp_ref"] > p_def["fp_ref"]
    assert p_pg["comma_ref"] > p_def["comma_ref"]

    with pytest.raises(ValueError, match="Unknown calibration profile"):
        det.resolve_calibration_profile("nonexistent")

    borderline_ai = (
        "Institutional optimization prioritizes systematic standardization, operational scalability, "
        "and procedural accountability across complex administrative configurations without exception. "
        "Quantitative instrumentation consolidates heterogeneous measurement protocols into uniform "
        "governance architectures throughout contemporary organizational environments."
    )
    natural_human = (
        "I noticed early on that our small team worked faster when we kept notes short. "
        "If a rule got in the way, we changed it, tested the log again, and wrote down what broke. "
        "My guess is that simple habits beat grand plans almost every week."
    )
    res_ai_def = det.compute_ai_revised_metrics(borderline_ai, priors=p_def)
    res_ai_pg = det.compute_ai_revised_metrics(borderline_ai, priors=p_pg)
    res_hu_pg = det.compute_ai_revised_metrics(natural_human, priors=p_pg)
    assert res_ai_def["pangram_alignment_risk"] > res_hu_pg["pangram_alignment_risk"] + 25.0
    assert res_ai_pg["pangram_alignment_risk"] >= res_ai_def["pangram_alignment_risk"]
    assert res_hu_pg["ai_revised_risk"] < 25.0

    # Bounded clamping for new priors & omission preserves calibration-file overrides
    cal_file = tmp_path / "cal_v06.json"
    cal_file.write_text(
        json.dumps(
            {
                "thresholds": {"max_ai_revised_risk": 51.0},
                "priors": {"s4_ref": 0.49, "nom_ref": 0.035, "fp_ref": 0.022, "comma_ref": 1.4},
            }
        ),
        encoding="utf-8",
    )
    t_over, p_over = det.load_calibration_file(str(cal_file))
    assert t_over["max_ai_revised_risk"] == 51.0

    # Omitting new keys from sample_style preserves calibration-file overrides
    kept = det.resolve_ai_revised_priors(priors=p_over, sample_style={"func_ratio": 0.41})
    assert kept["s4_ref"] == 0.49
    assert kept["nom_ref"] == 0.035
    assert kept["fp_ref"] == 0.022
    assert kept["comma_ref"] == 1.4

    low_clamp = det.resolve_ai_revised_priors(
        sample_style={"short4_ratio": 0.10, "nom_ratio": 0.001, "first_person_rate": 0.0, "commas_per_sent": 0.1}
    )
    assert low_clamp["s4_ref"] == 0.42
    assert low_clamp["nom_ref"] == 0.03
    assert low_clamp["fp_ref"] == 0.005
    assert low_clamp["comma_ref"] == 1.0

    high_clamp = det.resolve_ai_revised_priors(
        sample_style={"short4_ratio": 0.90, "nom_ratio": 0.25, "first_person_rate": 0.20, "commas_per_sent": 5.0}
    )
    assert high_clamp["s4_ref"] == 0.54
    assert high_clamp["nom_ref"] == 0.06
    assert high_clamp["fp_ref"] == 0.03
    assert high_clamp["comma_ref"] == 1.8

    # CLI precedence: profile -> calibration-file -> bounded sample
    doc_path = tmp_path / "doc.md"
    doc_path.write_text(natural_human, encoding="utf-8")
    sample_path = tmp_path / "sample.md"
    sample_path.write_text(natural_human, encoding="utf-8")

    class _StubEngine:
        def __init__(self, *args, **kwargs):
            self.preset = "fast"
            self.performer_model_id = "stub-p"
            self.observer_model_id = "stub-o"
            self.single_model = False
            self.load_seconds = 0.01

        def calibrate_from_sample(self, s_text, base_thresholds=None, base_priors=None):
            t = dict(det.DEFAULT_THRESHOLDS)
            if base_thresholds:
                t.update(base_thresholds)
            p = det.resolve_ai_revised_priors(priors=base_priors, sample_style={"short4_ratio": 0.53})
            return t, {
                "word_count": 30,
                "token_count": 35,
                "binoculars_score": 1.05,
                "ppl": 18.0,
                "base_ppl": 17.5,
                "top10_pct": 70.0,
                "rank1000plus_pct": 1.0,
                "sentence_nll_std": 0.5,
                "sentence_ppl_std": 6.0,
                "sentence_len_mean": 15.0,
                "sentence_len_std": 4.0,
                "ttr": 0.7,
                "stylometrics": {"short4_ratio": 0.53},
                "calibrated_priors": p,
            }

        def analyze_text(self, text, thresholds=None, **kwargs):
            return {
                "models": {"preset": "fast", "performer": "stub-p", "observer": "stub-o", "mode": "binoculars_dual"},
                "timing_seconds": {"model_load": 0.01, "scoring": 0.01},
                "thresholds": dict(thresholds or det.DEFAULT_THRESHOLDS),
                "overall_verdict": "PASS",
                "needs_rewrite": False,
                "hot_paragraphs": [],
                "flagged_ai_paragraphs": [],
                "flagged_gibberish_paragraphs": [],
                "flagged_windows": [],
                "worst_binoculars_score": 1.05,
                "document": {
                    "verdict": "PASS",
                    "reasons": [],
                    "ai_risk_score": 10.0,
                    "predictability_risk": 10.0,
                    "ai_revised_risk": 8.0,
                    "pangram_alignment_risk": 8.0,
                    "sweet_spot_warning": False,
                    "word_count": 30,
                    "token_count": 35,
                    "binoculars_score": 1.05,
                    "fast_detect_z": -0.5,
                    "self_curvature_z": -0.4,
                    "ppl": 18.0,
                    "base_ppl": 17.5,
                    "log_ppl": 2.89,
                    "cross_entropy": 2.86,
                    "top10_pct": 70.0,
                    "rank11_100_pct": 20.0,
                    "rank101_1000_pct": 9.0,
                    "rank1000plus_pct": 1.0,
                    "sentence_count": 2,
                    "sentence_nll_std": 0.5,
                    "sentence_ppl_std": 6.0,
                    "hot_sentences": [],
                    "longest_top10_runs": [],
                    "stylometrics": det._zero_stylometrics(),
                },
                "paragraphs": [],
                "sliding_windows": [],
            }

    monkeypatch.setattr(det, "MLXDetectorEngine", _StubEngine)

    assert det.main(["score", "--file", str(doc_path), "--calibration-profile", "pangram", "--json"]) == 0
    out_pg = json.loads(capsys.readouterr().out)
    assert out_pg["thresholds"]["max_ai_revised_risk"] == 44.0
    assert out_pg["thresholds"]["sweet_spot_ppl_max"] == 25.0

    assert (
        det.main(
            [
                "score",
                "--file",
                str(doc_path),
                "--calibration-profile",
                "pangram",
                "--calibration-file",
                str(cal_file),
                "--sample",
                str(sample_path),
                "--json",
            ]
        )
        == 0
    )
    out_prec = json.loads(capsys.readouterr().out)
    assert out_prec["thresholds"]["max_ai_revised_risk"] == 51.0
    assert out_prec["thresholds"]["sweet_spot_ppl_max"] == 25.0
    assert out_prec["sample_baseline"]["calibrated_priors"]["s4_ref"] == 0.53
    assert out_prec["sample_baseline"]["calibrated_priors"]["nom_ref"] == 0.035


def test_v06_amber_warning_and_pangram_amber_risk_tag():
    import re
    import numpy as np

    engine = object.__new__(det.MLXDetectorEngine)
    engine.performer_model_id = "stub-perf"
    engine.observer_model_id = "stub-obs"
    engine.single_model = False
    engine.preset = "fast"
    engine.load_seconds = 0.0

    def _tok_with_offsets(text: str):
        ids = []
        offsets = []
        for idx, m in enumerate(re.finditer(r"\S+", text), start=1):
            ids.append(idx)
            offsets.append((m.start(), m.end()))
        return ids, offsets

    def _score_tokens(token_ids, score_from_token_idx: int = 0):
        m = max(0, len(token_ids) - 1)
        nll_p = np.array([2.5 if i % 2 == 0 else 3.15 for i in range(m)], dtype=np.float32)
        xppl = np.full(m, float(np.mean(nll_p)) / 1.05 if m else 2.7, dtype=np.float32)
        ranks = np.array([5 if i % 3 != 0 else 40 for i in range(m)], dtype=np.int32)
        return {
            "nll_perf": nll_p,
            "nll_obs": np.full(m, 2.8, dtype=np.float32),
            "xppl": xppl,
            "var_obs": np.full(m, 1.0, dtype=np.float32),
            "mu_perf": np.full(m, -2.8, dtype=np.float32),
            "var_perf": np.full(m, 1.0, dtype=np.float32),
            "ranks": ranks,
        }

    engine._tokenize_with_offsets = _tok_with_offsets
    engine._score_tokens = _score_tokens

    amber_para = (
        "This policy has shaped how regional offices handle routine reporting during annual performance reviews. "
        "Some managers have noted that formal procedures can slow down local teams, yet they still rely on standard "
        "frameworks for consistency. Those arrangements balance administrative oversight with steady operations."
    )
    clean_para = (
        "I noticed early on that our small team worked faster when we kept notes short. "
        "If a rule got in the way, we changed it, tested the log again, and wrote down what broke. "
        "My guess is that simple habits beat grand plans almost every week."
    )
    amber_risk = det.compute_ai_revised_metrics(amber_para)["ai_revised_risk"]
    assert 44.0 <= amber_risk < 62.0

    doc = f"{amber_para}\n\n{clean_para}"
    rep_default = engine.analyze_text(doc, thresholds=dict(det.DEFAULT_THRESHOLDS))
    p1_def, p2_def = rep_default["paragraphs"]
    assert p1_def["verdict"] == "PASS"
    assert p1_def["amber_warning"] is True
    assert "pangram_amber_risk" in p1_def["lexical_tells"]

    assert p2_def["verdict"] == "PASS"
    assert p2_def["amber_warning"] is False
    assert "pangram_amber_risk" not in p2_def["lexical_tells"]

    assert "pangram_amber_risk" not in det.detect_lexical_tells(amber_para)

    t_pg, p_pg = det.resolve_calibration_profile("pangram")
    rep_pg = engine.analyze_text(doc, thresholds=t_pg, priors=p_pg)
    p1_pg = rep_pg["paragraphs"][0]
    assert p1_pg["verdict"] == "REJECT_AI"
    assert p1_pg["amber_warning"] is False
    assert "pangram_amber_risk" not in p1_pg["lexical_tells"]


def test_v06_rank_key_prefers_low_pangram_amber_risk():
    thresholds = dict(det.DEFAULT_THRESHOLDS)

    cand_low_amber = {
        "path": "low_risk.txt",
        "overall_verdict": "PASS",
        "cooled": True,
        "document": {
            "ai_risk_score": 25.0,
            "ai_revised_risk": 22.0,
            "pangram_alignment_risk": 18.0,
            "ppl": 20.0,
            "binoculars_score": 1.02,
        },
        "paragraphs": [{"is_prose": True, "lexical_tells": []}],
    }
    cand_in_amber = {
        "path": "amber_zone.txt",
        "overall_verdict": "PASS",
        "cooled": True,
        "document": {
            "ai_risk_score": 25.0,
            "ai_revised_risk": 52.0,
            "pangram_alignment_risk": 56.0,
            "ppl": 20.0,
            "binoculars_score": 1.04,
        },
        "paragraphs": [{"is_prose": True, "lexical_tells": []}],
    }
    ranked_std = sorted([cand_in_amber, cand_low_amber], key=lambda e: det._rank_key(e, thresholds=thresholds))
    assert [c["path"] for c in ranked_std] == ["low_risk.txt", "amber_zone.txt"]

    cc_low = {
        **cand_low_amber,
        "classifier_ai_prob": 0.15,
        "classifier_verdict": "PASS",
        "agreement": "both_pass",
    }
    cc_amber = {
        **cand_in_amber,
        "classifier_ai_prob": 0.15,
        "classifier_verdict": "PASS",
        "agreement": "both_pass",
    }
    ranked_cc = sorted([cc_amber, cc_low], key=lambda e: det._rank_key(e, thresholds=thresholds))
    assert [c["path"] for c in ranked_cc] == ["low_risk.txt", "amber_zone.txt"]

    min_a = {"path": "a.txt", "overall_verdict": "PASS", "cooled": True, "document": {"ai_risk_score": 10.0, "ppl": 19.0}}
    min_b = {"path": "b.txt", "overall_verdict": "PASS", "cooled": True, "document": {"ai_risk_score": 20.0, "ppl": 19.0}}
    assert [c["path"] for c in sorted([min_b, min_a], key=det._rank_key)] == ["a.txt", "b.txt"]
