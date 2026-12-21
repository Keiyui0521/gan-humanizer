"""Offline & mocked integration tests for Pangram caching, budget caps, audit logs, CLI probing, and R4/R5 hygiene."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import re
import sys
import urllib.error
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


def _fake_pangram_response(label: str = "Human", ai: float = 0.04, model: str = "default") -> dict:
    return {
        "headline": f"Mock {label} Verdict",
        "prediction": label,
        "fraction_ai": ai,
        "fraction_ai_assisted": 0.02,
        "fraction_human": round(1.0 - ai - 0.02, 4),
        "windows": [{"text": "SECRET_WINDOW_SAMPLE_TEXT_DO_NOT_LOG", "label": label}],
        "version": model,
    }


def _make_stub_report(
    text: str,
    *,
    para_specs: list[dict] | None = None,
    window_specs: list[dict] | None = None,
    overall_verdict: str | None = None,
) -> dict:
    """Build a synthetic analyze_text() report matching split_paragraphs(text) without loading MLX."""
    raw_paras = det.split_paragraphs(text)
    para_by_idx = {spec["paragraph_id"]: spec for spec in (para_specs or [])}
    paragraphs_out = []
    hot_paragraphs = []
    flagged_ai = []
    flagged_gib = []

    for p in raw_paras:
        if not p.is_prose:
            paragraphs_out.append(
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
                    "stylometrics": det._zero_stylometrics(),
                    "sweet_spot_warning": False,
                    "amber_warning": False,
                    "lexical_tells": [],
                    "echo_overlap_with_prev": 0.0,
                    "word_count": det.count_words(p.text),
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

        ov = para_by_idx.get(p.index, {})
        verdict = ov.get("verdict", "PASS")
        ai_risk = float(ov.get("ai_risk_score", 72.0 if verdict == "REJECT_AI" else 14.0))
        ai_rev = float(ov.get("ai_revised_risk", ai_risk))
        amber_w = bool(ov.get("amber_warning", False))
        ss_w = bool(ov.get("sweet_spot_warning", False))
        if verdict == "REJECT_AI":
            hot_paragraphs.append(p.index)
            flagged_ai.append(p.index)
        elif verdict == "REJECT_GIBBERISH":
            hot_paragraphs.append(p.index)
            flagged_gib.append(p.index)

        paragraphs_out.append(
            {
                "paragraph_id": p.index,
                "preview": p.text[:90],
                "is_prose": True,
                "verdict": verdict,
                "reasons": ov.get("reasons", ["mock flag"] if verdict != "PASS" else []),
                "ai_risk_score": ai_risk,
                "predictability_risk": ai_risk,
                "ai_revised_risk": ai_rev,
                "pangram_alignment_risk": ai_rev,
                "stylometrics": det._zero_stylometrics(),
                "sweet_spot_warning": ss_w,
                "amber_warning": amber_w,
                "lexical_tells": ["pangram_amber_risk"] if amber_w else [],
                "echo_overlap_with_prev": 0.0,
                "word_count": det.count_words(p.text),
                "token_count": max(15, det.count_words(p.text) + 4),
                "binoculars_score": ov.get("binoculars_score", 0.80 if verdict == "REJECT_AI" else 1.04),
                "fast_detect_z": -0.3,
                "self_curvature_z": -0.2,
                "ppl": ov.get("ppl", 9.0 if verdict == "REJECT_AI" else 19.0),
                "base_ppl": 18.0,
                "top10_pct": 85.0 if verdict == "REJECT_AI" else 68.0,
                "rank11_100_pct": 20.0,
                "rank101_1000_pct": 9.0,
                "rank1000plus_pct": 1.0,
                "sentence_count": 2,
                "sentence_nll_std": 0.4,
                "sentence_ppl_std": 6.5,
                "hot_sentences": [],
                "longest_top10_runs": [],
            }
        )

    sliding_windows = list(window_specs or [])
    flagged_windows = [w["window_id"] for w in sliding_windows if w.get("verdict") in ("REJECT_AI", "REJECT_GIBBERISH")]
    inferred_verdict = overall_verdict or ("REJECT_AI" if flagged_ai else "PASS")
    single_p = paragraphs_out[0] if len(paragraphs_out) == 1 and paragraphs_out[0]["is_prose"] else None
    doc_ai_risk = single_p["ai_risk_score"] if single_p else (72.0 if flagged_ai else 14.0)
    doc_ai_rev = single_p["ai_revised_risk"] if single_p else (50.0 if flagged_ai else 14.0)
    doc_bino = single_p["binoculars_score"] if single_p else (0.80 if flagged_ai else 1.04)
    doc_ppl = single_p["ppl"] if single_p else (9.0 if flagged_ai else 19.0)
    return {
        "models": {"preset": "fast", "performer": "stub-perf", "observer": "stub-obs", "mode": "binoculars_dual"},
        "timing_seconds": {"model_load": 0.01, "scoring": 0.01},
        "thresholds": dict(det.DEFAULT_THRESHOLDS),
        "overall_verdict": inferred_verdict,
        "needs_rewrite": inferred_verdict in ("REJECT_AI", "REJECT_GIBBERISH"),
        "hot_paragraphs": sorted(hot_paragraphs),
        "flagged_ai_paragraphs": flagged_ai,
        "flagged_gibberish_paragraphs": flagged_gib,
        "flagged_windows": flagged_windows,
        "worst_binoculars_score": 0.80 if flagged_ai else 1.04,
        "document": {
            "verdict": inferred_verdict,
            "reasons": [],
            "ai_risk_score": doc_ai_risk,
            "predictability_risk": doc_ai_risk,
            "ai_revised_risk": doc_ai_rev,
            "pangram_alignment_risk": doc_ai_rev,
            "sweet_spot_warning": False,
            "word_count": det.count_words(text),
            "token_count": max(20, det.count_words(text) + 5),
            "binoculars_score": doc_bino,
            "fast_detect_z": -0.3,
            "self_curvature_z": -0.2,
            "ppl": doc_ppl,
            "base_ppl": 18.0,
            "log_ppl": 2.94,
            "cross_entropy": 2.83,
            "top10_pct": 85.0 if flagged_ai else 68.0,
            "rank11_100_pct": 20.0,
            "rank101_1000_pct": 9.0,
            "rank1000plus_pct": 1.0,
            "sentence_count": 4,
            "sentence_nll_std": 0.4,
            "sentence_ppl_std": 6.5,
            "hot_sentences": [],
            "longest_top10_runs": [],
            "stylometrics": det._zero_stylometrics(),
        },
        "paragraphs": paragraphs_out,
        "sliding_windows": sliding_windows,
    }


# ---------------------------------------------------------------------------
# 1. SHA-256 Cache Hit/Miss & Corruption Recovery Tests
# ---------------------------------------------------------------------------


def test_pangram_sha256_cache_hit_miss_offline_and_env_override(tmp_path: Path, monkeypatch):
    sha_a, key_a = det.compute_pangram_cache_key("Alpha prose.", model="default")
    sha_b, key_b = det.compute_pangram_cache_key("Alpha prose.", model="v3")
    sha_c, key_c = det.compute_pangram_cache_key("Beta prose.", model="default")
    assert sha_a == sha_b and sha_a != sha_c
    assert len({key_a, key_b, key_c}) == 3

    cache_dir = tmp_path / "pg_cache"
    log_path = tmp_path / "pg_audit.jsonl"
    runner_calls = []

    def fake_runner(text: str, model: str = "default") -> dict:
        runner_calls.append((text, model))
        return _fake_pangram_response("Human", 0.03, model=model)

    # First call: cache miss -> calls runner once and writes cache
    tracker = det.PangramBudgetTracker(max_calls=2)
    res1, meta1 = det.execute_pangram_request(
        "Alpha prose.",
        model="default",
        cache_dir=cache_dir,
        use_cache=True,
        budget_tracker=tracker,
        log_path=log_path,
        mode="targeted",
        runner=fake_runner,
    )
    assert len(runner_calls) == 1
    assert meta1["cached"] is False
    assert meta1["live_call_made"] is True
    assert tracker.live_calls_used == 1
    assert (cache_dir / f"{key_a}.json").is_file()

    # Second call with identical (model, text): 100% offline without PANGRAM_API_KEY and with urlopen disabled
    monkeypatch.delenv("PANGRAM_API_KEY", raising=False)
    monkeypatch.setattr(det, "DEFAULT_PANGRAM_ENV_PATH", tmp_path / "nonexistent.env")

    def forbidden_urlopen(*args, **kwargs):
        raise AssertionError("urlopen must NEVER be called on a cache hit")

    monkeypatch.setattr(det.urllib.request, "urlopen", forbidden_urlopen)

    res2, meta2 = det.execute_pangram_request(
        "Alpha prose.",
        model="default",
        cache_dir=cache_dir,
        use_cache=True,
        budget_tracker=tracker,
        log_path=log_path,
        mode="targeted",
        runner=None,
    )
    assert res2 == res1
    assert meta2["cached"] is True
    assert meta2["live_call_made"] is False
    assert tracker.live_calls_used == 1  # Unchanged on cache hit

    # Different model for same text must miss cache
    _, meta_diff_model = det.execute_pangram_request(
        "Alpha prose.",
        model="v3",
        cache_dir=cache_dir,
        use_cache=True,
        budget_tracker=tracker,
        log_path=log_path,
        mode="targeted",
        runner=fake_runner,
    )
    assert meta_diff_model["cached"] is False
    assert len(runner_calls) == 2

    # use_cache=False bypasses cache even when cache entry exists
    _, meta_nocache = det.execute_pangram_request(
        "Alpha prose.",
        model="default",
        cache_dir=cache_dir,
        use_cache=False,
        budget_tracker=None,
        log_path=log_path,
        mode="targeted",
        runner=fake_runner,
    )
    assert meta_nocache["cached"] is False
    assert len(runner_calls) == 3

    # GAN_HUMANIZER_PANGRAM_CACHE_DIR env override when cache_dir=DEFAULT_PANGRAM_CACHE_DIR
    env_cache_dir = tmp_path / "env_cache"
    monkeypatch.setenv("GAN_HUMANIZER_PANGRAM_CACHE_DIR", str(env_cache_dir))
    det.execute_pangram_request(
        "Env override text.",
        model="default",
        cache_dir=det.DEFAULT_PANGRAM_CACHE_DIR,
        use_cache=True,
        log_path=None,
        runner=fake_runner,
    )
    _, env_key = det.compute_pangram_cache_key("Env override text.", model="default")
    assert (env_cache_dir / f"{env_key}.json").is_file()

    # Direct run_pangram_check() defaults to cache_dir=None, use_cache=False (no disk cache side-effects)
    monkeypatch.setenv("PANGRAM_API_KEY", "dummy-key-for-direct-call")
    http_calls = []

    class _FakeResp:
        def __init__(self, body: dict):
            self._b = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._b

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        det.urllib.request,
        "urlopen",
        lambda req, timeout=30: (
            http_calls.append(req.full_url),
            _FakeResp({"stage": "STAGE_SUCCESS", "result": _fake_pangram_response("Human", 0.01)}),
        )[1],
    )
    det.run_pangram_check("Alpha prose.", model="default", poll_interval=0.0)
    assert len(http_calls) == 1


def test_pangram_cache_corrupt_and_schema_mismatch_fallback(tmp_path: Path):
    cache_dir = tmp_path / "corrupt_cache"
    cache_dir.mkdir(parents=True)
    text = "Text with corrupt cache entries."
    text_sha, cache_key = det.compute_pangram_cache_key(text, model="default")
    cache_file = cache_dir / f"{cache_key}.json"

    bad_payloads = [
        "{truncated json",
        json.dumps(["not", "a", "dict"]),
        json.dumps({"cache_key": "wrong", "text_sha256": text_sha, "model": "default", "response": _fake_pangram_response()}),
        json.dumps({"cache_key": cache_key, "text_sha256": "wrong_sha", "model": "default", "response": _fake_pangram_response()}),
        json.dumps({"cache_key": cache_key, "text_sha256": text_sha, "model": "other_model", "response": _fake_pangram_response()}),
        json.dumps({"cache_key": cache_key, "text_sha256": text_sha, "model": "default", "response": {"headline": "incomplete"}}),
    ]

    for idx, bad in enumerate(bad_payloads, start=1):
        cache_file.write_text(bad, encoding="utf-8")
        calls = 0

        def runner(t: str, model: str = "default") -> dict:
            nonlocal calls
            calls += 1
            return _fake_pangram_response("Human", 0.02, model=model)

        res, meta = det.execute_pangram_request(
            text,
            model="default",
            cache_dir=cache_dir,
            use_cache=True,
            log_path=None,
            runner=runner,
        )
        assert calls == 1, f"Corrupt cache case #{idx} should fall back to cache miss"
        assert meta["cached"] is False
        assert res["prediction"] == "Human"
        # Cache file should now be repaired into valid schema
        repaired = json.loads(cache_file.read_text(encoding="utf-8"))
        assert repaired["cache_key"] == cache_key
        assert all(k in repaired["response"] for k in det.PANGRAM_RESPONSE_KEYS)


# ---------------------------------------------------------------------------
# 2. PangramBudgetTracker & Error-Slot Consumption Tests
# ---------------------------------------------------------------------------


def test_pangram_budget_tracker_persistence_and_fail_closed(tmp_path: Path, monkeypatch):
    budget_file = tmp_path / "budget.json"
    t1 = det.PangramBudgetTracker(max_calls=2, budget_file=budget_file)
    assert t1.remaining == 2
    assert t1.acquire_slot() == 1
    assert json.loads(budget_file.read_text(encoding="utf-8"))["live_calls_used"] == 1

    # Simulate new process / restart reading persisted budget_file
    t2 = det.PangramBudgetTracker(max_calls=2, budget_file=budget_file)
    assert t2.live_calls_used == 1
    assert t2.remaining == 1
    assert t2.acquire_slot() == 2
    assert t2.can_spend() is False
    with pytest.raises(det.PangramBudgetExceededError):
        t2.acquire_slot()

    # Negative max_calls rejected
    with pytest.raises(ValueError):
        det.PangramBudgetTracker(max_calls=-1)

    # Corrupt budget_file MUST fail closed with RuntimeError (never reset to 0)
    for bad_budget in [
        "{bad json",
        json.dumps([1, 2, 3]),
        json.dumps({}),
        json.dumps({"live_calls_used": -1}),
        json.dumps({"live_calls_used": True}),
        json.dumps({"live_calls_used": "2"}),
    ]:
        corrupt_path = tmp_path / "bad_budget.json"
        corrupt_path.write_text(bad_budget, encoding="utf-8")
        with pytest.raises(RuntimeError, match="Corrupt Pangram budget file"):
            det.PangramBudgetTracker(max_calls=5, budget_file=corrupt_path)

    # max_calls=0 allows cache hits offline, blocks cache misses before calling urlopen
    cache_dir = tmp_path / "cache"
    log_path = tmp_path / "audit.jsonl"
    det.execute_pangram_request(
        "Cached line.",
        model="default",
        cache_dir=cache_dir,
        use_cache=True,
        log_path=log_path,
        runner=lambda t, model="default": _fake_pangram_response(),
    )
    zero_tracker = det.PangramBudgetTracker(max_calls=0)
    monkeypatch.delenv("PANGRAM_API_KEY", raising=False)
    monkeypatch.setattr(det, "DEFAULT_PANGRAM_ENV_PATH", tmp_path / "no_env")
    monkeypatch.setattr(det.urllib.request, "urlopen", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no http")))

    hit_res, hit_meta = det.execute_pangram_request(
        "Cached line.",
        model="default",
        cache_dir=cache_dir,
        use_cache=True,
        budget_tracker=zero_tracker,
        log_path=log_path,
        runner=None,
    )
    assert hit_meta["cached"] is True
    assert hit_res["prediction"] == "Human"

    with pytest.raises(det.PangramBudgetExceededError):
        det.execute_pangram_request(
            "Uncached line.",
            model="default",
            cache_dir=cache_dir,
            use_cache=True,
            budget_tracker=zero_tracker,
            log_path=log_path,
            runner=None,
        )
    events = [json.loads(ln)["event"] for ln in log_path.read_text(encoding="utf-8").splitlines()]
    assert events[-1] == "budget_blocked"


def test_budget_slot_consumed_before_post_and_on_polling_error(tmp_path: Path, monkeypatch):
    budget_file = tmp_path / "err_budget.json"
    log_path = tmp_path / "err_audit.jsonl"
    tracker = det.PangramBudgetTracker(max_calls=3, budget_file=budget_file)
    monkeypatch.setenv("PANGRAM_API_KEY", "secret-test-key-xyz")

    class _FakeResp:
        def __init__(self, body: dict):
            self._b = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._b

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    # Case 1: POST succeeds, polling returns STAGE_FAILED -> slot was consumed before POST
    seq = [{"task_id": "t1", "stage": "STAGE_PENDING"}, {"task_id": "t1", "stage": "STAGE_FAILED", "error": "boom"}]
    monkeypatch.setattr(det.urllib.request, "urlopen", lambda req, timeout=30: _FakeResp(seq.pop(0)))
    with pytest.raises(RuntimeError, match="boom"):
        det.run_pangram_check(
            "Failing poll text.",
            poll_interval=0.0,
            budget_tracker=tracker,
            log_path=log_path,
            mode="full",
        )
    assert tracker.live_calls_used == 1
    assert json.loads(budget_file.read_text(encoding="utf-8"))["live_calls_used"] == 1

    # Case 2: POST itself raises URLError -> slot still consumed before POST dispatch
    def raise_url_err(req, timeout=30):
        raise urllib.error.URLError("network down")

    monkeypatch.setattr(det.urllib.request, "urlopen", raise_url_err)
    with pytest.raises(RuntimeError, match="network down"):
        det.run_pangram_check(
            "Failing submit text.",
            poll_interval=0.0,
            budget_tracker=tracker,
            log_path=log_path,
            mode="full",
        )
    assert tracker.live_calls_used == 2
    assert json.loads(budget_file.read_text(encoding="utf-8"))["live_calls_used"] == 2
    audit_raw = log_path.read_text(encoding="utf-8")
    assert "secret-test-key-xyz" not in audit_raw
    assert "Failing submit text" not in audit_raw


# ---------------------------------------------------------------------------
# 3. Privacy-Safe Audit Log Tests
# ---------------------------------------------------------------------------


def test_pangram_audit_log_privacy_and_allowed_keys_only(tmp_path: Path, monkeypatch):
    log_path = tmp_path / "privacy_audit.jsonl"
    cache_dir = tmp_path / "privacy_cache"
    monkeypatch.setenv("GAN_HUMANIZER_PANGRAM_LOG", str(log_path))
    monkeypatch.setenv("PANGRAM_API_KEY", "super-secret-api-token-98765")

    secret_prose = "UNIQUE_PRIVATE_PROSE_SENTINEL_42 about ordinary classroom notes and lab measurements."
    tracker = det.PangramBudgetTracker(max_calls=1)

    # 1. live_call
    det.execute_pangram_request(
        secret_prose,
        model="default",
        cache_dir=cache_dir,
        use_cache=True,
        budget_tracker=tracker,
        log_path=det.DEFAULT_PANGRAM_LOG_PATH,
        mode="targeted",
        runner=lambda t, model="default": _fake_pangram_response("Human", 0.02, model=model),
    )
    # 2. cache_hit
    det.execute_pangram_request(
        secret_prose,
        model="default",
        cache_dir=cache_dir,
        use_cache=True,
        budget_tracker=tracker,
        log_path=det.DEFAULT_PANGRAM_LOG_PATH,
        mode="targeted",
        runner=None,
    )
    # 3. budget_blocked
    with pytest.raises(det.PangramBudgetExceededError):
        det.execute_pangram_request(
            "SECOND_UNIQUE_PROSE_SENTINEL_99 uncached string.",
            model="default",
            cache_dir=cache_dir,
            use_cache=True,
            budget_tracker=tracker,
            log_path=det.DEFAULT_PANGRAM_LOG_PATH,
            mode="targeted",
            runner=None,
        )

    raw_log = log_path.read_text(encoding="utf-8")
    assert "UNIQUE_PRIVATE_PROSE_SENTINEL_42" not in raw_log
    assert "SECOND_UNIQUE_PROSE_SENTINEL_99" not in raw_log
    assert "SECRET_WINDOW_SAMPLE_TEXT_DO_NOT_LOG" not in raw_log
    assert "super-secret-api-token-98765" not in raw_log
    assert "Mock Human Verdict" not in raw_log

    allowed_keys = {
        "timestamp_utc",
        "event",
        "mode",
        "model",
        "text_sha256",
        "word_count",
        "char_count",
        "cache_hit",
        "live_call_made",
        "budget_used",
        "budget_limit",
    }
    lines = [json.loads(ln) for ln in raw_log.splitlines()]
    assert [ln["event"] for ln in lines] == ["live_call", "cache_hit", "budget_blocked"]
    for entry in lines:
        assert set(entry.keys()) == allowed_keys


# ---------------------------------------------------------------------------
# 4. CLI Targeted Probing, Mutual Exclusion, Validation & Budget Exit Codes
# ---------------------------------------------------------------------------


def test_cli_score_targeted_probing_scopes_clean_doc_and_validation(tmp_path: Path, monkeypatch, capsys):
    p1_heading = "# Study Title"
    p2_hot = "Hot paragraph two needs probing because local detector flagged it clearly enough."
    p3_clean = "Clean paragraph three has ordinary wording and should never be sent to Pangram."
    p4_hot = "Hot paragraph four also triggered a local flag and sits in hot_paragraphs too."
    doc_text = f"{p1_heading}\n\n{p2_hot}\n\n{p3_clean}\n\n{p4_hot}"
    doc_path = tmp_path / "essay.md"
    doc_path.write_text(doc_text, encoding="utf-8")

    p2_start = doc_text.index(p2_hot)
    p4_end = doc_text.index(p4_hot) + len(p4_hot)
    cross_window_span = doc_text[p2_start:p4_end]

    scenario = {"mode": "hot_paras"}

    class _StubEngine:
        def __init__(self, *args, **kwargs):
            self.preset = "fast"
            self.performer_model_id = "stub-p"
            self.observer_model_id = "stub-o"
            self.single_model = False
            self.load_seconds = 0.01

        def analyze_text(self, text, **kwargs):
            m = scenario["mode"]
            if m == "hot_paras":
                return _make_stub_report(
                    text,
                    para_specs=[
                        {"paragraph_id": 2, "verdict": "REJECT_AI", "ai_risk_score": 81.0},
                        {"paragraph_id": 3, "verdict": "PASS", "ai_risk_score": 12.0},
                        {"paragraph_id": 4, "verdict": "REJECT_AI", "ai_risk_score": 74.0},
                    ],
                    window_specs=[
                        {
                            "window_id": 1,
                            "sentence_range": [1, 3],
                            "char_range": [p2_start, p4_end],
                            "paragraph_ids": [2, 3, 4],
                            "verdict": "REJECT_AI",
                            "ai_risk_score": 70.0,
                            "ai_revised_risk": 55.0,
                        }
                    ],
                )
            if m == "window_only":
                return _make_stub_report(
                    text,
                    para_specs=[
                        {"paragraph_id": 2, "verdict": "PASS", "ai_risk_score": 18.0},
                        {"paragraph_id": 3, "verdict": "PASS", "ai_risk_score": 18.0},
                        {"paragraph_id": 4, "verdict": "PASS", "ai_risk_score": 18.0},
                    ],
                    window_specs=[
                        {
                            "window_id": 1,
                            "sentence_range": [1, 3],
                            "char_range": [p2_start, p4_end],
                            "paragraph_ids": [2, 3, 4],
                            "verdict": "REJECT_AI",
                            "ai_risk_score": 68.0,
                            "ai_revised_risk": 58.0,
                        }
                    ],
                    overall_verdict="PASS",
                )
            if m == "amber_only":
                return _make_stub_report(
                    text,
                    para_specs=[
                        {"paragraph_id": 2, "verdict": "PASS", "ai_risk_score": 48.0, "ai_revised_risk": 48.0, "amber_warning": True},
                        {"paragraph_id": 3, "verdict": "PASS", "ai_risk_score": 12.0},
                        {"paragraph_id": 4, "verdict": "PASS", "ai_risk_score": 15.0},
                    ],
                    window_specs=[],
                    overall_verdict="PASS",
                )
            return _make_stub_report(
                text,
                para_specs=[
                    {"paragraph_id": 2, "verdict": "PASS", "ai_risk_score": 12.0},
                    {"paragraph_id": 3, "verdict": "PASS", "ai_risk_score": 11.0},
                    {"paragraph_id": 4, "verdict": "PASS", "ai_risk_score": 10.0},
                ],
                window_specs=[],
                overall_verdict="PASS",
            )

    probed_texts: list[str] = []

    def fake_pangram(text: str, model: str = "default") -> dict:
        probed_texts.append(text)
        return _fake_pangram_response("AI" if "Hot" in text else "Human", 0.85 if "Hot" in text else 0.05, model=model)

    monkeypatch.setattr(det, "MLXDetectorEngine", _StubEngine)
    monkeypatch.setattr(det, "run_pangram_check", fake_pangram)

    cache_dir = tmp_path / "cli_cache"
    log_path = tmp_path / "cli_audit.jsonl"

    # A. auto scope with hot_paragraphs -> probes ONLY P2 and P4 (never full doc, never P3)
    rc = det.main(
        [
            "score",
            "--file",
            str(doc_path),
            "--pangram-probe",
            "--pangram-cache-dir",
            str(cache_dir),
            "--pangram-log-file",
            str(log_path),
            "--json",
        ]
    )
    assert rc == 0
    out_a = json.loads(capsys.readouterr().out)
    assert probed_texts == [p2_hot, p4_hot]
    assert doc_text not in probed_texts
    assert out_a["pangram"]["mode"] == "targeted"
    assert [s["paragraph_id"] for s in out_a["pangram"]["probed_segments"]] == [2, 4]
    assert out_a["pangram"]["live_calls_made"] == 2
    assert out_a["pangram"]["cache_hits"] == 0

    # Repeat identical probe -> hits cache (0 new calls)
    probed_texts.clear()
    rc_cached = det.main(
        [
            "score",
            "--file",
            str(doc_path),
            "--pangram-probe",
            "--pangram-cache-dir",
            str(cache_dir),
            "--pangram-log-file",
            str(log_path),
            "--json",
        ]
    )
    assert rc_cached == 0
    out_cached = json.loads(capsys.readouterr().out)
    assert probed_texts == []
    assert out_cached["pangram"]["cache_hits"] == 2
    assert out_cached["pangram"]["live_calls_made"] == 0

    # B. --pangram-max-targets 1 caps hot paragraphs to top 1 by ai_risk_score (P2=81 > P4=74)
    probed_texts.clear()
    rc_cap = det.main(
        [
            "score",
            "--file",
            str(doc_path),
            "--pangram-probe",
            "--pangram-max-targets",
            "1",
            "--no-pangram-cache",
            "--pangram-log-file",
            str(log_path),
            "--json",
        ]
    )
    assert rc_cap == 0
    out_cap = json.loads(capsys.readouterr().out)
    assert probed_texts == [p2_hot]
    assert len(out_cap["pangram"]["probed_segments"]) == 1

    # C. --pangram-scope window extracts exact cross-boundary span even when hot_paragraphs exist
    probed_texts.clear()
    rc_win = det.main(
        [
            "score",
            "--file",
            str(doc_path),
            "--pangram-probe",
            "--pangram-scope",
            "window",
            "--no-pangram-cache",
            "--pangram-log-file",
            str(log_path),
            "--json",
        ]
    )
    assert rc_win == 0
    out_win = json.loads(capsys.readouterr().out)
    assert probed_texts == [cross_window_span]
    assert out_win["pangram"]["probed_segments"][0]["target_type"] == "window"
    assert out_win["pangram"]["probed_segments"][0]["window_id"] == 1
    assert out_win["pangram"]["probed_segments"][0]["paragraph_ids"] == [2, 3, 4]

    # D. auto scope with 0 hot_paragraphs and 1 flagged window -> probes that cross-boundary window
    scenario["mode"] = "window_only"
    probed_texts.clear()
    rc_auto_win = det.main(
        [
            "score",
            "--file",
            str(doc_path),
            "--pangram-probe",
            "--no-pangram-cache",
            "--pangram-log-file",
            str(log_path),
            "--json",
        ]
    )
    assert rc_auto_win == 0
    out_auto_win = json.loads(capsys.readouterr().out)
    assert probed_texts == [cross_window_span]
    assert out_auto_win["pangram"]["probed_segments"][0]["target_type"] == "window"

    # E. auto scope with amber_warning paragraph -> probes amber paragraph P2
    scenario["mode"] = "amber_only"
    probed_texts.clear()
    rc_amber = det.main(
        [
            "score",
            "--file",
            str(doc_path),
            "--pangram-probe",
            "--no-pangram-cache",
            "--pangram-log-file",
            str(log_path),
            "--json",
        ]
    )
    assert rc_amber == 0
    out_amber = json.loads(capsys.readouterr().out)
    assert probed_texts == [p2_hot]
    assert out_amber["pangram"]["probed_segments"][0]["paragraph_id"] == 2

    # F. Clean document -> 0 live calls & skipped_reason == "no_flagged_segments"
    scenario["mode"] = "clean"
    probed_texts.clear()
    rc_clean = det.main(
        [
            "score",
            "--file",
            str(doc_path),
            "--pangram-probe",
            "--no-pangram-cache",
            "--pangram-log-file",
            str(log_path),
            "--json",
        ]
    )
    assert rc_clean == 0
    out_clean = json.loads(capsys.readouterr().out)
    assert probed_texts == []
    assert out_clean["pangram"]["skipped_reason"] == "no_flagged_segments"
    assert out_clean["pangram"]["live_calls_made"] == 0
    assert out_clean["pangram"]["probed_segments"] == []

    # G. --pangram-targets deduplication ("3,2,3" -> [3, 2])
    probed_texts.clear()
    rc_explicit = det.main(
        [
            "score",
            "--file",
            str(doc_path),
            "--pangram-probe",
            "--pangram-targets",
            "3,2,3",
            "--no-pangram-cache",
            "--pangram-log-file",
            str(log_path),
            "--json",
        ]
    )
    assert rc_explicit == 0
    out_explicit = json.loads(capsys.readouterr().out)
    assert probed_texts == [p3_clean, p2_hot]
    assert [s["paragraph_id"] for s in out_explicit["pangram"]["probed_segments"]] == [3, 2]

    # H. Validation & mutual exclusion failures must exit before any API call
    probed_texts.clear()
    bad_arg_lists = [
        ["score", "--file", str(doc_path), "--pangram", "--pangram-probe"],
        ["score", "--file", str(doc_path), "--pangram", "--pangram-targets", "2"],
        ["score", "--file", str(doc_path), "--pangram", "--pangram-scope", "window"],
        ["score", "--file", str(doc_path), "--pangram", "--pangram-max-targets", "2"],
        ["score", "--file", str(doc_path), "--pangram-probe", "--pangram-budget", "-1"],
        ["score", "--file", str(doc_path), "--pangram-probe", "--pangram-max-targets", "0"],
        ["score", "--file", str(doc_path), "--pangram-probe", "--pangram-targets", "abc"],
        ["score", "--file", str(doc_path), "--pangram-probe", "--pangram-targets", "0"],
        ["score", "--file", str(doc_path), "--pangram-probe", "--pangram-targets", "2,,3"],
        ["score", "--file", str(doc_path), "--pangram-probe", "--pangram-targets", "99"],
        ["score", "--file", str(doc_path), "--pangram-probe", "--pangram-targets", "1"],  # SKIP heading
    ]
    for bad_argv in bad_arg_lists:
        with pytest.raises(SystemExit) as exc_info:
            det.main(bad_argv)
        assert exc_info.value.code == 2
        capsys.readouterr()
    assert probed_texts == []


def test_cli_compare_targeted_probing_and_budget_exit_codes(tmp_path: Path, monkeypatch, capsys):
    orig_text = "Original AI paragraph with predictable phrasing across the whole sample."
    cand1_text = "Candidate one slightly rephrased yet still uncooled relative to original."
    cand2_text = "Candidate two plain human rewrite that cools smoothly inside sweet spot."
    orig_p = tmp_path / "orig.txt"
    c1_p = tmp_path / "c1.txt"
    c2_p = tmp_path / "c2.txt"
    orig_p.write_text(orig_text, encoding="utf-8")
    c1_p.write_text(cand1_text, encoding="utf-8")
    c2_p.write_text(cand2_text, encoding="utf-8")

    compare_mode = {"cooled": False}

    class _StubCmpEngine:
        def __init__(self, *args, **kwargs):
            self.preset = "fast"
            self.performer_model_id = "stub-p"
            self.observer_model_id = "stub-o"
            self.single_model = False
            self.load_seconds = 0.01

        def analyze_text(self, text, **kwargs):
            if text == orig_text:
                return _make_stub_report(
                    text,
                    para_specs=[{"paragraph_id": 1, "verdict": "REJECT_AI", "ai_risk_score": 80.0, "ppl": 8.5, "binoculars_score": 0.78}],
                    overall_verdict="REJECT_AI",
                )
            if not compare_mode["cooled"]:
                # Fails to cool -> REJECT_AI worse than orig
                return _make_stub_report(
                    text,
                    para_specs=[{"paragraph_id": 1, "verdict": "REJECT_AI", "ai_risk_score": 85.0, "ppl": 8.0, "binoculars_score": 0.76}],
                    overall_verdict="REJECT_AI",
                )
            if text == cand1_text:
                return _make_stub_report(
                    text,
                    para_specs=[{"paragraph_id": 1, "verdict": "PASS", "ai_risk_score": 45.0, "ai_revised_risk": 45.0, "ppl": 21.0, "binoculars_score": 1.00}],
                    overall_verdict="PASS",
                )
            return _make_stub_report(
                text,
                para_specs=[{"paragraph_id": 1, "verdict": "PASS", "ai_risk_score": 14.0, "ai_revised_risk": 12.0, "ppl": 19.5, "binoculars_score": 1.05}],
                overall_verdict="PASS",
            )

    probed = []
    monkeypatch.setattr(det, "MLXDetectorEngine", _StubCmpEngine)
    monkeypatch.setattr(
        det,
        "run_pangram_check",
        lambda text, model="default": (probed.append(text), _fake_pangram_response("Human", 0.02, model=model))[1],
    )

    log_path = tmp_path / "cmp_audit.jsonl"

    # 1. Mutual exclusion on compare
    with pytest.raises(SystemExit) as exc_info:
        det.main(["compare", "--orig", str(orig_p), "--candidates", str(c1_p), "--pangram", "--pangram-probe"])
    assert exc_info.value.code == 2
    capsys.readouterr()

    # 2. recommended is None -> 0 live calls
    rc_none = det.main(
        [
            "compare",
            "--orig",
            str(orig_p),
            "--candidates",
            str(c1_p),
            "--pangram-probe",
            "--no-pangram-cache",
            "--pangram-log-file",
            str(log_path),
            "--json",
        ]
    )
    assert rc_none == 0
    out_none = json.loads(capsys.readouterr().out)
    assert probed == []
    assert out_none["recommended_candidate"] is None
    assert out_none["pangram"]["skipped_reason"] == "no_cooled_recommended_candidate"
    assert out_none["pangram"]["live_calls_made"] == 0

    # 3. recommended exists -> probes ONLY recommended (c2), NEVER orig or c1
    compare_mode["cooled"] = True
    probed.clear()
    rc_rec = det.main(
        [
            "compare",
            "--orig",
            str(orig_p),
            "--candidates",
            str(c1_p),
            str(c2_p),
            "--pangram-probe",
            "--no-pangram-cache",
            "--pangram-log-file",
            str(log_path),
            "--json",
        ]
    )
    assert rc_rec == 0
    out_rec = json.loads(capsys.readouterr().out)
    assert out_rec["recommended_candidate"] == str(c2_p)
    assert probed == [cand2_text]
    assert out_rec["pangram"]["recommended_path"] == str(c2_p)
    assert out_rec["pangram"]["live_calls_made"] == 1

    # 4. compare --pangram-probe with budget 0 -> exit code 2, valid JSON, no traceback
    probed.clear()
    rc_cmp_blk = det.main(
        [
            "compare",
            "--orig",
            str(orig_p),
            "--candidates",
            str(c2_p),
            "--pangram-probe",
            "--pangram-budget",
            "0",
            "--no-pangram-cache",
            "--pangram-log-file",
            str(log_path),
            "--json",
        ]
    )
    assert rc_cmp_blk == 2
    out_cmp_blk = json.loads(capsys.readouterr().out)
    assert probed == []
    assert out_cmp_blk["pangram"]["status"] == "budget_blocked"
    assert out_cmp_blk["pangram_meta"]["budget_exhausted"] is True

    # 5. compare --pangram --pangram-budget 1 -> orig ok, recommended budget_blocked => partial_budget_blocked, exit 0
    probed.clear()
    rc_cmp_partial = det.main(
        [
            "compare",
            "--orig",
            str(orig_p),
            "--candidates",
            str(c2_p),
            "--pangram",
            "--pangram-budget",
            "1",
            "--no-pangram-cache",
            "--pangram-log-file",
            str(log_path),
            "--json",
        ]
    )
    assert rc_cmp_partial == 0
    out_cmp_partial = json.loads(capsys.readouterr().out)
    assert probed == [orig_text]
    assert out_cmp_partial["pangram"]["status"] == "partial_budget_blocked"
    assert out_cmp_partial["pangram"]["original"] is not None
    assert out_cmp_partial["pangram"]["recommended"] is None

    # 6. Human formatter coverage for compare
    human_cmp = det.format_compare_human(out_rec)
    assert "Pangram [targeted" in human_cmp
    assert str(c2_p) in human_cmp
    human_cmp_blk = det.format_compare_human(out_cmp_blk)
    assert "exhausted=True" in human_cmp_blk


def test_cli_score_budget_exhausted_exit_codes_and_human_formatter(tmp_path: Path, monkeypatch, capsys):
    p1 = "First hot paragraph with enough words to score and probe cleanly in budget test."
    p2 = "Second hot paragraph with enough words to hit budget limit on the second segment."
    doc_path = tmp_path / "two_hot.md"
    doc_path.write_text(f"{p1}\n\n{p2}", encoding="utf-8")

    class _StubEngine:
        def __init__(self, *args, **kwargs):
            self.preset = "fast"
            self.performer_model_id = "stub-p"
            self.observer_model_id = "stub-o"
            self.single_model = False
            self.load_seconds = 0.01

        def analyze_text(self, text, **kwargs):
            return _make_stub_report(
                text,
                para_specs=[
                    {"paragraph_id": 1, "verdict": "REJECT_AI", "ai_risk_score": 85.0},
                    {"paragraph_id": 2, "verdict": "REJECT_AI", "ai_risk_score": 78.0},
                ],
            )

    monkeypatch.setattr(det, "MLXDetectorEngine", _StubEngine)
    monkeypatch.setattr(
        det,
        "run_pangram_check",
        lambda text, model="default": _fake_pangram_response("AI", 0.91, model=model),
    )

    log_path = tmp_path / "score_budget_audit.jsonl"

    # 1. score --pangram --pangram-budget 0 -> exit code 2, valid JSON
    rc_full_zero = det.main(
        [
            "score",
            "--file",
            str(doc_path),
            "--pangram",
            "--pangram-budget",
            "0",
            "--no-pangram-cache",
            "--pangram-log-file",
            str(log_path),
            "--json",
        ]
    )
    assert rc_full_zero == 2
    out_full_zero = json.loads(capsys.readouterr().out)
    assert out_full_zero["pangram"] is None
    assert out_full_zero["pangram_meta"]["status"] == "budget_blocked"
    assert out_full_zero["pangram_meta"]["budget_exhausted"] is True
    assert "budget_blocked" in det.format_score_human(out_full_zero, label="two_hot.md")

    # 2. score --pangram-probe --pangram-budget 0 -> exit code 2, 0 ok segments
    rc_probe_zero = det.main(
        [
            "score",
            "--file",
            str(doc_path),
            "--pangram-probe",
            "--pangram-budget",
            "0",
            "--no-pangram-cache",
            "--pangram-log-file",
            str(log_path),
            "--json",
        ]
    )
    assert rc_probe_zero == 2
    out_probe_zero = json.loads(capsys.readouterr().out)
    assert out_probe_zero["pangram_meta"]["status"] == "budget_blocked"
    assert out_probe_zero["pangram"]["probed_segments"][0]["status"] == "budget_blocked"

    # 3. score --pangram-probe --pangram-budget 1 -> 1 ok + 1 budget_blocked => partial_budget_blocked, exit 0
    rc_probe_partial = det.main(
        [
            "score",
            "--file",
            str(doc_path),
            "--pangram-probe",
            "--pangram-budget",
            "1",
            "--no-pangram-cache",
            "--pangram-log-file",
            str(log_path),
            "--json",
        ]
    )
    assert rc_probe_partial == 0
    out_probe_partial = json.loads(capsys.readouterr().out)
    assert out_probe_partial["pangram_meta"]["status"] == "partial_budget_blocked"
    assert out_probe_partial["pangram"]["budget_exhausted"] is True
    assert [s["status"] for s in out_probe_partial["pangram"]["probed_segments"]] == ["ok", "budget_blocked"]

    human_partial = det.format_score_human(out_probe_partial, label="two_hot.md")
    assert "Pangram [targeted/auto" in human_partial
    assert "exhausted=True" in human_partial
    assert "Pangram P1 (live," in human_partial
    assert "Pangram P2 (budget_blocked," in human_partial

    # Verify amber_warning rendering in format_score_human
    amber_rep = _make_stub_report(
        p1,
        para_specs=[{"paragraph_id": 1, "verdict": "PASS", "ai_risk_score": 48.0, "ai_revised_risk": 48.0, "amber_warning": True}],
        overall_verdict="PASS",
    )
    assert "amber_warning:" in det.format_score_human(amber_rep, label="amber.md")


# ---------------------------------------------------------------------------
# 5. Static R4/R5 Privacy & Baseline Integrity Hygiene Guard
# ---------------------------------------------------------------------------


def test_r4_r5_static_repo_hygiene():
    # Construct banned literals dynamically so this test file itself never trips naive string scans.
    r4_name_1 = "".join(["Short_Essay_", "Innateness_", "Fo", "dor_", "Revised"])
    r4_name_2 = "".join(["response ", "essay"])
    banned_course_re = re.compile("".join([r"phil", r"\s*2230"]), re.IGNORECASE)
    banned_tid_prefix = "".join(["trn:", "oid:::"])

    # Load real local PANGRAM_API_KEY if present on this machine to ensure it is never committed in repo
    real_api_key = os.environ.get("PANGRAM_API_KEY", "").strip()
    local_env = Path.home() / ".config" / "gan-humanizer" / ".env"
    if not real_api_key and local_env.is_file():
        for raw_ln in local_env.read_text(encoding="utf-8").splitlines():
            if "PANGRAM_API_KEY" in raw_ln and "=" in raw_ln:
                val = raw_ln.split("=", 1)[1].strip().strip("\"\x27")
                if val:
                    real_api_key = val
                    break

    secret_assign_re = re.compile(
        r"""(?:PANGRAM_API_KEY|x-api-key)\s*[:=]\s*["\x27]?([A-Za-z0-9_\-]{20,})["\x27]?"""
    )

    scan_targets = [
        REPO_ROOT / "skills",
        REPO_ROOT / "benchmarks",
        REPO_ROOT / "tests",
        REPO_ROOT / "README.md",
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / "install.sh",
    ]
    text_exts = {".py", ".md", ".json", ".toml", ".sh", ".txt"}

    files_to_scan: list[Path] = []
    for target in scan_targets:
        if target.is_file():
            files_to_scan.append(target)
        elif target.is_dir():
            for fp in sorted(target.rglob("*")):
                if not fp.is_file():
                    continue
                if any(part in {"__pycache__", ".venv", ".pytest_cache", ".git"} for part in fp.parts):
                    continue
                if fp.suffix.lower() in text_exts:
                    files_to_scan.append(fp)

    assert files_to_scan, "Expected repo files to scan"
    for fp in files_to_scan:
        rel = fp.relative_to(REPO_ROOT).as_posix()
        txt = fp.read_text(encoding="utf-8")
        assert r4_name_1 not in txt, f"R4 violation ({r4_name_1}) in {rel}"
        assert r4_name_2.lower() not in txt.lower(), f"R4 violation ({r4_name_2}) in {rel}"
        assert not banned_course_re.search(txt), f"R5 course-tag leak in {rel}"
        assert banned_tid_prefix not in txt.lower(), f"R5 Turnitin ID leak in {rel}"
        if real_api_key and len(real_api_key) >= 12:
            assert real_api_key not in txt, f"R5 real PANGRAM_API_KEY value leaked in {rel}"
        for m in secret_assign_re.finditer(txt):
            val = m.group(1)
            # Ignore obvious test/doc placeholders
            if not any(tok in val.lower() for tok in ("dummy", "mock", "test", "example", "placeholder", "your_")):
                raise AssertionError(f"Suspicious API key assignment in {rel}: {val[:8]}...")
# ---------------------------------------------------------------------------
# 6. Gate 2 Regression Tests (Missing Key, Read-Only Cache, Concurrency, CLI)
# ---------------------------------------------------------------------------


def test_missing_api_key_does_not_spend_budget_or_log_live_call(tmp_path: Path, monkeypatch):
    cache_dir = tmp_path / "cache"
    budget_file = tmp_path / "budget.json"
    log_path = tmp_path / "audit.jsonl"
    monkeypatch.delenv("PANGRAM_API_KEY", raising=False)
    monkeypatch.setattr(det, "DEFAULT_PANGRAM_ENV_PATH", tmp_path / "missing.env")
    monkeypatch.setattr(
        det.urllib.request,
        "urlopen",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("urlopen must not be called without key")),
    )

    tracker = det.PangramBudgetTracker(max_calls=2, budget_file=budget_file)
    with pytest.raises(RuntimeError, match="PANGRAM_API_KEY"):
        det.execute_pangram_request(
            "Uncached text with missing key.",
            model="default",
            cache_dir=cache_dir,
            use_cache=True,
            budget_tracker=tracker,
            log_path=log_path,
            mode="full",
            runner=None,
        )

    assert tracker.live_calls_used == 0
    assert tracker.remaining == 2
    assert not budget_file.exists()
    if log_path.exists():
        entries = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert all(not e.get("live_call_made") for e in entries)

    # Pre-populate cache entry (via a temporary mocked runner), then verify cache hit still works with missing key
    cached_text = "Pre-cached text for offline missing-key hit."
    det.execute_pangram_request(
        cached_text,
        model="default",
        cache_dir=cache_dir,
        use_cache=True,
        budget_tracker=None,
        log_path=None,
        runner=lambda t, model="default": _fake_pangram_response("Human", 0.01, model=model),
    )
    hit_res, hit_meta = det.execute_pangram_request(
        cached_text,
        model="default",
        cache_dir=cache_dir,
        use_cache=True,
        budget_tracker=tracker,
        log_path=log_path,
        mode="targeted",
        runner=None,
    )
    assert hit_meta["cached"] is True
    assert hit_meta["live_call_made"] is False
    assert hit_res["prediction"] == "Human"
    assert tracker.live_calls_used == 0


def test_readonly_cache_dir_warns_returns_result_and_writes_audit_log(tmp_path: Path, capsys):
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("chmod 0o500 does not block writes when running as root")

    ro_cache = tmp_path / "ro_cache"
    ro_cache.mkdir(parents=True)
    ro_cache.chmod(0o500)
    log_path = tmp_path / "ro_audit.jsonl"
    tracker = det.PangramBudgetTracker(max_calls=2)

    try:
        res, meta = det.execute_pangram_request(
            "Prose written while cache dir is read-only.",
            model="default",
            cache_dir=ro_cache,
            use_cache=True,
            budget_tracker=tracker,
            log_path=log_path,
            mode="targeted",
            runner=lambda t, model="default": _fake_pangram_response("Human", 0.03, model=model),
        )
    finally:
        ro_cache.chmod(0o700)

    stderr_out = capsys.readouterr().err
    assert "Warning: failed to write Pangram cache" in stderr_out
    assert res["prediction"] == "Human"
    assert meta["cached"] is False
    assert meta["live_call_made"] is True
    assert "cache_write_error" in meta
    assert tracker.live_calls_used == 1

    entries = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(entries) == 1
    assert entries[0]["event"] == "live_call"
    assert entries[0]["live_call_made"] is True


def test_concurrent_budget_tracker_multi_instance_exact_cap(tmp_path: Path):
    from concurrent.futures import ThreadPoolExecutor

    budget_file = tmp_path / "concurrent_budget.json"
    t_a = det.PangramBudgetTracker(max_calls=2, budget_file=budget_file)
    t_b = det.PangramBudgetTracker(max_calls=2, budget_file=budget_file)

    def _attempt(idx: int) -> bool:
        tracker = t_a if idx % 2 == 0 else det.PangramBudgetTracker(max_calls=2, budget_file=budget_file)
        if idx % 3 == 0:
            tracker = t_b
        try:
            tracker.acquire_slot()
            return True
        except det.PangramBudgetExceededError:
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(_attempt, range(12)))

    assert sum(1 for ok in outcomes if ok) == 2
    assert sum(1 for ok in outcomes if not ok) == 10
    assert json.loads(budget_file.read_text(encoding="utf-8"))["live_calls_used"] == 2
    assert det.PangramBudgetTracker(max_calls=2, budget_file=budget_file).live_calls_used == 2
    assert det.PangramBudgetTracker(max_calls=2, budget_file=budget_file).can_spend() is False


def test_cli_score_rejects_targeted_flags_without_probe_and_allows_plain_score(tmp_path: Path, monkeypatch, capsys):
    doc_path = tmp_path / "plain.md"
    doc_path.write_text("Plain prose paragraph with enough words for normal scoring without probe.", encoding="utf-8")

    class _StubEngine:
        def __init__(self, *args, **kwargs):
            self.preset = "fast"
            self.performer_model_id = "stub-p"
            self.observer_model_id = "stub-o"
            self.single_model = False
            self.load_seconds = 0.01

        def analyze_text(self, text, **kwargs):
            return _make_stub_report(text, para_specs=[{"paragraph_id": 1, "verdict": "PASS", "ai_risk_score": 12.0}], overall_verdict="PASS")

    monkeypatch.setattr(det, "MLXDetectorEngine", _StubEngine)

    for bad_argv in [
        ["score", "--file", str(doc_path), "--pangram-targets", "1"],
        ["score", "--file", str(doc_path), "--pangram-scope", "window"],
        ["score", "--file", str(doc_path), "--pangram-scope", "paragraph"],
        ["score", "--file", str(doc_path), "--pangram-max-targets", "2"],
    ]:
        with pytest.raises(SystemExit) as exc_info:
            det.main(bad_argv)
        assert exc_info.value.code == 2
        capsys.readouterr()

    # Normal score without any Pangram flags continues to exit 0
    assert det.main(["score", "--file", str(doc_path), "--json"]) == 0
    out_plain = json.loads(capsys.readouterr().out)
    assert out_plain["pangram"] is None
    assert out_plain["pangram_meta"] is None
