"""Offline unit tests for local_rewriter.py (v0.7.0 heterogeneous GGUF generator)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REWRITER_PATH = REPO_ROOT / "skills" / "gan-humanizer" / "scripts" / "local_rewriter.py"


def _load_rewriter():
    spec = importlib.util.spec_from_file_location("local_rewriter", REWRITER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["local_rewriter"] = mod
    spec.loader.exec_module(mod)
    return mod


lr = _load_rewriter()


def test_split_document_blocks_excludes_headings_and_references():
    doc = (
        "# Sample Essay Title\n\n"
        "First prose paragraph discusses empirical memory errors in adults.\n\n"
        "## 1. Background\n\n"
        "Second prose paragraph explains why source cues fade over time.\n\n"
        "## References\n\n"
        "Smith, J. (2020). Memory retrieval. *Cognitive Journal, 14*(2), 10-25.\n\n"
        "Lee, K. (2021). Attribution bias. *Mind Review, 8*(1), 44-59.\n"
    )
    blocks = lr.split_document_blocks(doc)
    prose_ids = [b.index for b in blocks if b.is_prose]
    non_prose_ids = [b.index for b in blocks if not b.is_prose]
    assert prose_ids == [2, 4]
    assert non_prose_ids == [1, 3, 5, 6, 7]


def test_build_completion_prompt_uses_exact_non_chat_format():
    draft = "The committee reached a clear consensus after reviewing three proposals."
    prompt = lr.build_completion_prompt(draft)
    assert prompt.startswith("Rewrite the text below so it reads like a person wrote it")
    assert draft in prompt
    assert prompt.endswith("\n\n### Rewritten:\n\n")


def test_rewrite_paragraph_retries_on_cjk_language_drift():
    calls = []

    def fake_completion(url: str, prompt: str, n_predict: int) -> str:
        calls.append((url, n_predict))
        if len(calls) == 1:
            return "这是一段意外漂移成中文的改写结果，应该被自动重试。"
        return "After looking over three proposals, the committee settled on one clear plan."

    out, attempts = lr.rewrite_paragraph(
        "The committee reached a clear consensus after reviewing three proposals.",
        completion_fn=fake_completion,
    )
    assert attempts == 2
    assert len(calls) == 2
    assert "committee settled" in out


def test_rewrite_document_targets_only_requested_paragraphs():
    doc = (
        "# Title\n\n"
        "Paragraph two is untouched.\n\n"
        "Paragraph three should be rewritten by the local model.\n\n"
        "## References\n\n"
        "Doe, A. (2019). Sample citation. *Press*.\n"
    )

    def fake_completion(url: str, prompt: str, n_predict: int) -> str:
        return "Local heterogeneous rewrite of paragraph three."

    out, report = lr.rewrite_document(
        doc,
        target_paragraphs={3},
        completion_fn=fake_completion,
    )
    assert "Paragraph two is untouched." in out
    assert "Local heterogeneous rewrite of paragraph three." in out
    assert "Doe, A. (2019). Sample citation. *Press*." in out
    actions = {r["paragraph_id"]: r["action"] for r in report}
    assert actions == {1: "skip", 2: "skip", 3: "rewritten", 4: "skip", 5: "skip"}


def test_cli_dry_run_json(tmp_path: Path):
    sample = tmp_path / "sample.md"
    sample.write_text(
        "# Heading\n\nFirst body paragraph with enough words to count as prose.\n\n## References\n\nRef A (2020).\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, str(REWRITER_PATH), "--input", str(sample), "--dry-run", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert data["dry_run"] is True
    assert data["mode"] == "document"
    actions = {p["paragraph_id"]: p["action"] for p in data["paragraphs"]}
    assert actions == {1: "skip", 2: "dry_run_target", 3: "skip", 4: "skip"}
