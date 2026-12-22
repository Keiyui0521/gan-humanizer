#!/usr/bin/env python3
"""
Local Heterogeneous Generator CLI for gan-humanizer (v0.7.0).

Runs a locally fine-tuned non-frontier GGUF humanizer weight (default:
`jialinyyzz/humanizer`, fine-tuned from Gemma-4-12B) via `llama.cpp`'s
`llama-server` completion endpoint on Apple Silicon Metal / CPU.

Breaking out of same-model RLHF probability manifolds:
  - Frontier LLMs rewriting their own drafts stay on the same token distribution
    and frequently plateau in commercial AI-revised detectors.
  - This CLI routes paragraph rewriting through an independent local fine-tuned
    text-completion weight using its exact training prompt (`prompt_format.json`)
    and official sampling parameters (`temperature=1.0`, `top_p=0.95`, `top_k=0`,
    `min_p=0.0`, `repeat_penalty=1.0`, stop on EOS only), leaving headings and
    `## References` / `## Bibliography` sections byte-identical.
  - The frontier agent then acts strictly as `D_fidelity` (restoring any slipped
    verbatim quotes, citations, or factual slips without polishing the prose back
    into frontier-LLM cadence).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

DEFAULT_HF_REPO = "jialinyyzz/humanizer"
DEFAULT_GGUF_FILENAME = "humanizer-12b-Q4_K_M.gguf"
DEFAULT_SERVER_URL = "http://127.0.0.1:18080"

DEFAULT_PROMPT_FORMAT: Dict[str, Any] = {
    "style": "legacy",
    "sep": "\n\n### Rewritten:\n\n",
    "instr": (
        "Rewrite the text below so it reads like a person wrote it, not a language model.\n\n"
        "Reorganize it as you see fit. Vary sentence length on purpose. Cut hedging,\n"
        "throat-clearing, and any sentence that only announces what comes next.\n"
        "Prefer the concrete word over the abstract one. It is fine to sound uneven.\n\n"
        "Every fact, number, unit, date, name and quotation must survive unchanged."
    ),
    "chat": False,
}

_HEADING_RE = re.compile(r"^\s{0,3}(?:#{1,6}\s+|[-*_]{3,}\s*$|```)")
_REFERENCES_HEADING_RE = re.compile(
    r"^\s{0,3}#{1,6}\s+(?:references|reference|bibliography|works\s+cited)\s*$",
    re.IGNORECASE,
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


@dataclass
class DocBlock:
    index: int          # 1-based block index (matches ai_detector.py paragraph_id)
    text: str
    is_prose: bool


def split_document_blocks(text: str) -> List[DocBlock]:
    """Split markdown into blank-line blocks, marking headings and References non-prose."""
    blocks: List[DocBlock] = []
    in_references = False
    idx = 0
    for match in re.finditer(r"(?:^|\n\s*\n)([^\n].*?)(?=\n\s*\n|\Z)", text.strip(), flags=re.DOTALL):
        stripped = match.group(1).strip()
        if not stripped:
            continue
        lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        is_heading_only = len(lines) == 1 and bool(_HEADING_RE.match(lines[0]))
        if is_heading_only and _REFERENCES_HEADING_RE.match(lines[0]):
            in_references = True
        elif is_heading_only and in_references:
            in_references = False
        idx += 1
        blocks.append(DocBlock(index=idx, text=stripped, is_prose=(not is_heading_only) and (not in_references)))
    return blocks


def build_completion_prompt(draft: str, prompt_format: Optional[Dict[str, Any]] = None) -> str:
    """Assemble the exact non-chat completion prompt expected by `jialinyyzz/humanizer`."""
    fmt = prompt_format or DEFAULT_PROMPT_FORMAT
    instr = str(fmt.get("instr", DEFAULT_PROMPT_FORMAT["instr"]))
    sep = str(fmt.get("sep", DEFAULT_PROMPT_FORMAT["sep"]))
    return f"{instr}\n\n{draft.strip()}{sep}"


def load_prompt_format(prompt_format_path: Optional[str] = None, hf_repo: str = DEFAULT_HF_REPO) -> Dict[str, Any]:
    """Load `prompt_format.json` from local path, HF cache, or built-in default."""
    if prompt_format_path:
        return json.loads(Path(prompt_format_path).read_text(encoding="utf-8"))
    try:
        from huggingface_hub import hf_hub_download  # type: ignore
        cached = hf_hub_download(hf_repo, "prompt_format.json", local_files_only=True)
        return json.loads(Path(cached).read_text(encoding="utf-8"))
    except Exception:
        return dict(DEFAULT_PROMPT_FORMAT)


def resolve_gguf_path(gguf_path: Optional[str], hf_repo: str, gguf_filename: str, allow_download: bool = False) -> Path:
    """Locate a local GGUF file either directly or in the HuggingFace cache."""
    if gguf_path:
        p = Path(gguf_path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"GGUF model file not found: {p}")
        return p
    from huggingface_hub import hf_hub_download  # type: ignore
    resolved = hf_hub_download(hf_repo, gguf_filename, local_files_only=not allow_download)
    return Path(resolved)


def is_english_text(text: str) -> bool:
    """Return True when input text is predominantly Latin/English (not CJK)."""
    cjk = len(_CJK_RE.findall(text))
    latin = len(re.findall(r"[A-Za-z]", text))
    return latin >= max(10, cjk * 4)


def post_completion(
    server_url: str,
    prompt: str,
    n_predict: int = 600,
    temperature: float = 1.0,
    top_p: float = 0.95,
    timeout: int = 180,
) -> str:
    """Call llama-server `/completion` with official non-chat sampling parameters."""
    url = server_url.rstrip("/") + "/completion"
    payload = json.dumps(
        {
            "prompt": prompt,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": 0,
            "min_p": 0.0,
            "repeat_penalty": 1.0,
            "n_predict": n_predict,
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data.get("content", "")).strip()


def rewrite_paragraph(
    draft: str,
    server_url: str = DEFAULT_SERVER_URL,
    prompt_format: Optional[Dict[str, Any]] = None,
    n_predict: int = 600,
    max_retries: int = 3,
    single_paragraph: bool = True,
    completion_fn: Optional[Callable[[str, str, int], str]] = None,
) -> Tuple[str, int]:
    """Rewrite one prose paragraph with automatic language-drift retry (per AGENTS.md).

    Returns `(rewritten_text, attempts_used)`.
    """
    prompt = build_completion_prompt(draft, prompt_format=prompt_format)
    expect_english = is_english_text(draft)
    caller = completion_fn or (lambda u, p, n: post_completion(u, p, n_predict=n))

    last_out = ""
    for attempt in range(1, max(1, max_retries) + 1):
        raw = caller(server_url, prompt, n_predict).strip()
        if single_paragraph:
            raw = re.sub(r"\s*\n+\s*", " ", raw).strip()
        last_out = raw
        if not raw:
            continue
        if expect_english and len(_CJK_RE.findall(raw)) > 2:
            # Known rare edge case on jargon-heavy English drafts: resample with same settings
            continue
        return raw, attempt
    return last_out, max(1, max_retries)


def parse_target_paragraphs(spec: Optional[str]) -> Optional[Set[int]]:
    """Parse comma-separated 1-based paragraph indices (e.g. '2,4,7')."""
    if not spec:
        return None
    out: Set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        out.add(int(part))
    return out or None


def start_llama_server(
    gguf_path: Path,
    host: str = "127.0.0.1",
    port: int = 18080,
    ctx_size: int = 4096,
    ngl: int = 99,
    startup_timeout: int = 90,
) -> subprocess.Popen[bytes]:
    """Launch `llama-server` and block until `/health` returns HTTP 200."""
    binary = shutil.which("llama-server")
    if not binary:
        raise FileNotFoundError(
            "`llama-server` not found on PATH. Install with `brew install llama.cpp` on macOS."
        )
    proc = subprocess.Popen(
        [
            binary,
            "-m",
            str(gguf_path),
            "--host",
            host,
            "--port",
            str(port),
            "-c",
            str(ctx_size),
            "-ngl",
            str(ngl),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    health_url = f"http://{host}:{port}/health"
    deadline = time.time() + startup_timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            err = (proc.stderr.read() if proc.stderr else b"").decode("utf-8", errors="replace")
            raise RuntimeError(f"llama-server exited prematurely ({proc.returncode}): {err[-400:]}")
        try:
            with urllib.request.urlopen(health_url, timeout=2) as r:
                if r.status == 200:
                    return proc
        except Exception:
            time.sleep(1.0)
    proc.terminate()
    raise TimeoutError(f"llama-server did not become healthy at {health_url} within {startup_timeout}s")


def rewrite_document(
    text: str,
    target_paragraphs: Optional[Set[int]] = None,
    server_url: str = DEFAULT_SERVER_URL,
    prompt_format: Optional[Dict[str, Any]] = None,
    n_predict: int = 600,
    max_retries: int = 3,
    dry_run: bool = False,
    completion_fn: Optional[Callable[[str, str, int], str]] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Rewrite selected prose paragraphs in a markdown document, preserving structure."""
    blocks = split_document_blocks(text)
    out_blocks: List[str] = []
    report: List[Dict[str, Any]] = []

    for blk in blocks:
        should_rewrite = blk.is_prose and (target_paragraphs is None or blk.index in target_paragraphs)
        if not should_rewrite:
            out_blocks.append(blk.text)
            report.append(
                {
                    "paragraph_id": blk.index,
                    "action": "skip",
                    "reason": "non_prose" if not blk.is_prose else "not_targeted",
                    "orig_words": len(blk.text.split()),
                }
            )
            continue

        if dry_run:
            out_blocks.append(blk.text)
            report.append(
                {
                    "paragraph_id": blk.index,
                    "action": "dry_run_target",
                    "orig_words": len(blk.text.split()),
                }
            )
            continue

        t0 = time.perf_counter()
        rewritten, attempts = rewrite_paragraph(
            blk.text,
            server_url=server_url,
            prompt_format=prompt_format,
            n_predict=n_predict,
            max_retries=max_retries,
            completion_fn=completion_fn,
        )
        dt = round(time.perf_counter() - t0, 2)
        out_blocks.append(rewritten)
        report.append(
            {
                "paragraph_id": blk.index,
                "action": "rewritten",
                "attempts": attempts,
                "seconds": dt,
                "orig_words": len(blk.text.split()),
                "new_words": len(rewritten.split()),
            }
        )

    return "\n\n".join(out_blocks) + "\n", report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="local_rewriter.py",
        description="Local heterogeneous GGUF humanizer generator (llama.cpp + jialinyyzz/humanizer).",
    )
    p.add_argument("--input", "-i", required=True, help="Input markdown/text file.")
    p.add_argument("--output", "-o", default=None, help="Output file path (required unless --variants-dir or --dry-run).")
    p.add_argument(
        "--paragraphs",
        default=None,
        help="Optional comma-separated 1-based paragraph IDs (matching ai_detector.py paragraph_id) to rewrite.",
    )
    p.add_argument(
        "--variants",
        type=int,
        default=1,
        help="Number of independent samples per targeted paragraph (default: 1; use 3 for Best-of-3).",
    )
    p.add_argument(
        "--variants-dir",
        default=None,
        help="Directory to save per-paragraph variant files (`p{id}_A.txt`, `p{id}_B.txt`, ...) when --variants > 1.",
    )
    p.add_argument("--server-url", default=DEFAULT_SERVER_URL, help=f"Existing llama-server URL (default: {DEFAULT_SERVER_URL}).")
    p.add_argument("--auto-server", action="store_true", help="Automatically start and stop a local llama-server.")
    p.add_argument("--gguf", default=None, help="Path to local GGUF model file (overrides HF cache lookup).")
    p.add_argument("--hf-repo", default=DEFAULT_HF_REPO, help=f"HuggingFace repo for GGUF lookup (default: {DEFAULT_HF_REPO}).")
    p.add_argument("--gguf-filename", default=DEFAULT_GGUF_FILENAME, help=f"GGUF filename in HF repo (default: {DEFAULT_GGUF_FILENAME}).")
    p.add_argument("--allow-download", action="store_true", help="Allow downloading GGUF from HF Hub if not cached locally.")
    p.add_argument("--prompt-format", default=None, help="Optional path to prompt_format.json.")
    p.add_argument("--n-predict", type=int, default=600, help="Max tokens per paragraph (default: 600).")
    p.add_argument("--max-retries", type=int, default=3, help="Retries on language drift / empty output (default: 3).")
    p.add_argument("--dry-run", action="store_true", help="Show which paragraphs would be rewritten without calling llama-server.")
    p.add_argument("--json", action="store_true", help="Emit JSON summary on stdout.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    src_text = Path(args.input).read_text(encoding="utf-8")
    targets = parse_target_paragraphs(args.paragraphs)
    prompt_fmt = load_prompt_format(args.prompt_format, hf_repo=args.hf_repo)

    server_proc: Optional[subprocess.Popen[bytes]] = None
    try:
        if args.auto_server and not args.dry_run:
            gguf = resolve_gguf_path(args.gguf, args.hf_repo, args.gguf_filename, allow_download=args.allow_download)
            m = re.match(r"^https?://([^:/]+):(\d+)", args.server_url)
            host, port = (m.group(1), int(m.group(2))) if m else ("127.0.0.1", 18080)
            server_proc = start_llama_server(gguf, host=host, port=port)

        if args.variants > 1:
            if not args.variants_dir and not args.dry_run:
                raise SystemExit("--variants-dir is required when --variants > 1 (unless --dry-run)")
            vdir = Path(args.variants_dir) if args.variants_dir else None
            if vdir:
                vdir.mkdir(parents=True, exist_ok=True)
            blocks = split_document_blocks(src_text)
            letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            variant_report: List[Dict[str, Any]] = []
            for blk in blocks:
                if not blk.is_prose or (targets is not None and blk.index not in targets):
                    continue
                files: List[str] = []
                for vi in range(args.variants):
                    tag = letters[vi] if vi < len(letters) else str(vi + 1)
                    if args.dry_run:
                        files.append(f"p{blk.index}_{tag}.txt")
                        continue
                    rewritten, _ = rewrite_paragraph(
                        blk.text,
                        server_url=args.server_url,
                        prompt_format=prompt_fmt,
                        n_predict=args.n_predict,
                        max_retries=args.max_retries,
                    )
                    assert vdir is not None
                    out_f = vdir / f"p{blk.index}_{tag}.txt"
                    out_f.write_text(rewritten + "\n", encoding="utf-8")
                    files.append(str(out_f))
                variant_report.append({"paragraph_id": blk.index, "variants": files})
            payload = {"mode": "variants", "dry_run": args.dry_run, "results": variant_report}
            print(json.dumps(payload, indent=2) if args.json else f"Generated variants for {len(variant_report)} paragraph(s).")
            return 0

        rewritten_doc, report = rewrite_document(
            src_text,
            target_paragraphs=targets,
            server_url=args.server_url,
            prompt_format=prompt_fmt,
            n_predict=args.n_predict,
            max_retries=args.max_retries,
            dry_run=args.dry_run,
        )
        if args.output and not args.dry_run:
            Path(args.output).write_text(rewritten_doc, encoding="utf-8")
        payload = {"mode": "document", "dry_run": args.dry_run, "output": args.output, "paragraphs": report}
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            n_rw = sum(1 for r in report if r["action"] in ("rewritten", "dry_run_target"))
            print(f"Processed {len(report)} blocks ({n_rw} targeted). Output: {args.output or '(dry-run)'}")
        return 0
    finally:
        if server_proc is not None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=5)
            except Exception:
                server_proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
