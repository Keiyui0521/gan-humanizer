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

