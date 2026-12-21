#!/usr/bin/env python3
"""
Reproducible 100% offline Pangram calibration & separation evaluator for gan-humanizer.

Compares:
  - v0.5.0 baseline (frozen compute_v05_ai_revised_risk + max_ai_revised_risk=62.0)
  - v0.6.0 default profile (--calibration-profile default, max_ai_revised_risk=62.0)
  - v0.6.0 pangram profile (--calibration-profile pangram, max_ai_revised_risk=44.0)
  - v0.6.0 pangram_alignment_risk component

Modes:
  1. Default / CI-safe fixtures mode (`--fixtures`, used automatically when neither
     `--runs-root` nor `GAN_HUMANIZER_RUNS_ROOT` is set): runs on strictly synthetic,
     anonymized prose and cross-section boundary test cases in
     `benchmarks/pangram_offline_fixtures.json`.
  2. External runs-root mode (`--runs-root <path>` or `GAN_HUMANIZER_RUNS_ROOT`):
     discovers saved run directories purely by JSON/markdown schema (zero hardcoded
     private dataset names), evaluates saved Pangram-scored drafts and cross-section
     boundary evidence, and outputs strictly anonymized aggregate metrics.

Makes ZERO live API calls and requires NO API keys.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DETECTOR_PATH = REPO_ROOT / "skills" / "gan-humanizer" / "scripts" / "ai_detector.py"
DEFAULT_FIXTURES_PATH = REPO_ROOT / "benchmarks" / "pangram_offline_fixtures.json"

V05_MAX_AI_REVISED_RISK = 62.0
V05_SWEET_SPOT_PPL_MAX = 28.0
V05_PRIORS: Dict[str, float] = {
    "f_ref": 0.40,
    "a_ref": 0.055,
    "w_ref": 5.25,
    "c_ref": 0.14,
    "p_ref": 0.18,
    "hyph_ref": 0.10,
}

STYLOMETRIC_FEATURES: Tuple[str, ...] = (
    "mean_word_len",
    "consec_long_ratio",
    "func_ratio",
    "hyphen_per_sent",
    "det_ratio",
    "short4_ratio",
    "nom_ratio",
    "first_person_rate",
    "commas_per_sent",
    "long_sent_ratio",
)


def _load_detector():
    spec = importlib.util.spec_from_file_location("ai_detector", DETECTOR_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load ai_detector.py from {DETECTOR_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ai_detector"] = mod
    spec.loader.exec_module(mod)
    return mod


def compute_v05_ai_revised_risk(
    det: Any,
    text: str,
    span_metrics: Optional[Dict[str, Any]] = None,
    priors: Optional[Dict[str, float]] = None,
    sweet_spot_ppl_max: float = V05_SWEET_SPOT_PPL_MAX,
) -> float:
    """Frozen v0.5.0 Axis 2 formula so baseline comparisons stay permanently reproducible."""
    metrics = det.compute_ai_revised_metrics(
        text,
        span_metrics=span_metrics,
        priors=priors,
        sweet_spot_ppl_max=sweet_spot_ppl_max,
    )
    st = metrics["stylometrics"]
    if not any(float(st.get(k, 0.0)) > 0.0 for k in ("func_ratio", "mean_word_len", "short4_ratio")):
        return 0.0

    ref = dict(V05_PRIORS)
    if priors:
        for k in ref:
            if k in priors and priors[k] is not None:
                ref[k] = float(priors[k])

    func_def = float(np.clip((ref["f_ref"] - st["func_ratio"]) / 0.16, 0.0, 1.0))
    aux_def = float(np.clip((ref["a_ref"] - st["aux_ratio"]) / 0.045, 0.0, 1.0))
    wlen_exc = float(np.clip((st["mean_word_len"] - ref["w_ref"]) / 0.90, 0.0, 1.0))
    clong_exc = float(np.clip((st["consec_long_ratio"] - ref["c_ref"]) / 0.12, 0.0, 1.0))
    pron_def = float(np.clip((ref["p_ref"] - st["pron_opener_rate"]) / 0.16, 0.0, 1.0))
    hyph_exc = float(np.clip((st["hyphen_per_sent"] - ref["hyph_ref"]) / 0.65, 0.0, 1.0))
    disc_tells = float(
        np.clip(
            st["bin_contrast_per_sent"] * 2.5
            + st["triad_per_sent"] * 3.0
            + st["gerund_opener_rate"] * 2.0,
            0.0,
            1.0,
        )
    )

    base = (
        0.24 * func_def
        + 0.18 * aux_def
        + 0.14 * wlen_exc
        + 0.14 * clong_exc
        + 0.10 * pron_def
        + 0.10 * hyph_exc
        + 0.10 * disc_tells
    ) * 100.0

    if span_metrics is not None:
        rank1k = float(span_metrics.get("rank1000plus_pct") or 0.0)
        ppl_val = span_metrics.get("ppl")
        if rank1k > 2.5 and ((ppl_val is not None and float(ppl_val) > sweet_spot_ppl_max) or st["func_ratio"] < 0.32):
            base += 8.0

    return round(float(np.clip(base, 0.0, 100.0)), 2)


def compute_roc_auc(labels: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def compute_classification_metrics(
    labels: Sequence[int],
    scores: Sequence[float],
    threshold: float,
) -> Dict[str, Any]:
    preds = [1 if s >= threshold else 0 for s in scores]
    tp = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 1)
    fp = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 0)
    tn = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 0)
    precision = round(tp / (tp + fp), 4) if (tp + fp) else 0.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) else 0.0
    fpr = round(fp / (fp + tn), 4) if (fp + tn) else 0.0
    f1 = round((2 * precision * recall) / (precision + recall), 4) if (precision + recall) else 0.0
    return {
        "threshold": threshold,
        "roc_auc": compute_roc_auc(labels, scores),
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def summarize_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    labels = [int(r["label"]) for r in records]
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos

    v05_scores = [float(r["v05_risk"]) for r in records]
    v06_def_scores = [float(r["v06_default_risk"]) for r in records]
    v06_pg_scores = [float(r["v06_pangram_risk"]) for r in records]
    v06_align_scores = [float(r["v06_pangram_align"]) for r in records]

    amber_records = [r for r in records if int(r["label"]) == 1 and 38.0 <= float(r["v05_risk"]) < 62.0]
    n_amber = len(amber_records)

    feature_sep: Dict[str, Dict[str, Any]] = {}
    for feat in STYLOMETRIC_FEATURES:
        vals = [float(r["stylometrics"].get(feat, 0.0)) for r in records]
        pos_vals = [v for y, v in zip(labels, vals) if y == 1]
        neg_vals = [v for y, v in zip(labels, vals) if y == 0]
        auc = compute_roc_auc(labels, vals)
        abs_auc = round(max(auc, 1.0 - auc), 4) if auc is not None else None
        feature_sep[feat] = {
            "flagged_mean": round(float(np.mean(pos_vals)), 4) if pos_vals else None,
            "cleared_mean": round(float(np.mean(neg_vals)), 4) if neg_vals else None,
            "abs_auc": abs_auc,
        }

    return {
        "n_total": len(records),
        "n_flagged": n_pos,
        "n_cleared": n_neg,
        "models": {
            "v05_baseline": compute_classification_metrics(labels, v05_scores, V05_MAX_AI_REVISED_RISK),
            "v06_default": compute_classification_metrics(labels, v06_def_scores, 62.0),
            "v06_pangram": compute_classification_metrics(labels, v06_pg_scores, 44.0),
            "v06_pangram_alignment": compute_classification_metrics(labels, v06_align_scores, 40.0),
        },
        "amber_zone": {
            "n_flagged_amber_38_61": n_amber,
            "v05_caught": sum(1 for r in amber_records if float(r["v05_risk"]) >= 62.0),
            "v06_default_caught": sum(1 for r in amber_records if float(r["v06_default_risk"]) >= 62.0),
            "v06_default_amber_warning_caught": sum(1 for r in amber_records if float(r["v06_default_risk"]) >= 42.0),
            "v06_pangram_caught": sum(1 for r in amber_records if float(r["v06_pangram_risk"]) >= 44.0),
            "v06_pangram_recall": round(
                sum(1 for r in amber_records if float(r["v06_pangram_risk"]) >= 44.0) / n_amber, 4
            ) if n_amber else None,
        },
        "feature_separation": feature_sep,
    }


def _score_record(
    det: Any,
    text: str,
    label: int,
    span_metrics: Optional[Dict[str, Any]],
    pred_risk: float,
    def_priors: Dict[str, float],
    pg_priors: Dict[str, float],
) -> Dict[str, Any]:
    v05_rev = compute_v05_ai_revised_risk(
        det,
        text,
        span_metrics=span_metrics,
        priors=def_priors,
        sweet_spot_ppl_max=V05_SWEET_SPOT_PPL_MAX,
    )
    v06_def = det.compute_ai_revised_metrics(
        text,
        span_metrics=span_metrics,
        priors=def_priors,
        sweet_spot_ppl_max=28.0,
    )
    v06_pg = det.compute_ai_revised_metrics(
        text,
        span_metrics=span_metrics,
        priors=pg_priors,
        sweet_spot_ppl_max=25.0,
    )
    return {
        "label": int(label),
        "stylometrics": v06_def["stylometrics"],
        "v05_risk": round(max(pred_risk, v05_rev), 2),
        "v06_default_risk": round(max(pred_risk, float(v06_def["ai_revised_risk"])), 2),
        "v06_pangram_risk": round(max(pred_risk, float(v06_pg["ai_revised_risk"])), 2),
        "v06_pangram_align": round(float(v06_pg["pangram_alignment_risk"]), 2),
    }


def evaluate_fixtures(det: Any, fixtures_path: Path) -> Dict[str, Any]:
    if not fixtures_path.is_file():
        raise FileNotFoundError(f"Fixtures file not found: {fixtures_path}")
    payload = json.loads(fixtures_path.read_text(encoding="utf-8"))
    _, def_priors = det.resolve_calibration_profile("default")
    _, pg_priors = det.resolve_calibration_profile("pangram")

    records: List[Dict[str, Any]] = []
    for item in payload.get("paragraphs") or []:
        sm = item.get("span_metrics") or {}
        pred_risk = float(sm.get("predictability_risk") or 0.0)
        rec = _score_record(
            det=det,
            text=str(item["text"]),
            label=int(item["label"]),
            span_metrics={"rank1000plus_pct": sm.get("rank1000plus_pct", 0.0), "ppl": sm.get("ppl")},
            pred_risk=pred_risk,
            def_priors=def_priors,
            pg_priors=pg_priors,
        )
        records.append(rec)

    boundary_cases: List[Dict[str, Any]] = []
    for case in payload.get("cross_section_cases") or []:
        sec_a = str(case["section_a"])
        sec_b = str(case["section_b"])
        stitched = sec_a + "\n\n" + sec_b
        m_a = det.compute_ai_revised_metrics(sec_a, priors=pg_priors, sweet_spot_ppl_max=25.0)
        m_b = det.compute_ai_revised_metrics(sec_b, priors=pg_priors, sweet_spot_ppl_max=25.0)
        m_st = det.compute_ai_revised_metrics(stitched, priors=pg_priors, sweet_spot_ppl_max=25.0)
        v05_st = compute_v05_ai_revised_risk(det, stitched, priors=def_priors)
        flagged_v06_pg = float(m_st["ai_revised_risk"]) >= 44.0
        boundary_cases.append(
            {
                "id": str(case["id"]),
                "expected_boundary_flag": bool(case.get("expected_boundary_flag", False)),
                "v05_stitched_risk": v05_st,
                "v06_pangram_section_a_risk": float(m_a["ai_revised_risk"]),
                "v06_pangram_section_b_risk": float(m_b["ai_revised_risk"]),
                "v06_pangram_stitched_risk": float(m_st["ai_revised_risk"]),
                "v06_pangram_flagged": flagged_v06_pg,
                "matched_expectation": flagged_v06_pg == bool(case.get("expected_boundary_flag", False)),
            }
        )

    return {
        "mode": "fixtures",
        "live_api_calls": 0,
        "datasets": {
            "Synthetic Fixtures": summarize_records(records),
        },
        "combined": summarize_records(records),
        "cross_section_boundary": {
            "n_cases": len(boundary_cases),
            "cases": boundary_cases,
            "all_matched": all(c["matched_expectation"] for c in boundary_cases),
        },
    }


def _is_pangram_score_report(obj: Any) -> bool:
    return (
        isinstance(obj, dict)
        and isinstance(obj.get("pangram"), dict)
        and isinstance(obj["pangram"].get("windows"), list)
        and obj["pangram"].get("fraction_ai") is not None
    )


def _resolve_doc_text_path(run_dir: Path, file_field: str) -> Optional[Path]:
    if not file_field:
        return None
    f_path = Path(file_field)
    fname = f_path.name
    for cand in (
        f_path,
        run_dir / file_field,
        run_dir / "candidates" / fname,
        run_dir / "versions" / fname,
    ):
        if cand.is_file():
            return cand
    return None


def _discover_runs_by_schema(runs_root: Path) -> List[Path]:
    discovered: List[Path] = []
    for entry in sorted(runs_root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        cands_dir = entry / "candidates"
        if not cands_dir.is_dir():
            continue
        for jf in sorted(cands_dir.glob("*.json")):
            try:
                obj = json.loads(jf.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if _is_pangram_score_report(obj):
                discovered.append(entry)
                break
    return discovered


def _paragraph_pangram_ai_share(p_start: int, p_end: int, pg_windows: List[Dict[str, Any]]) -> Optional[float]:
    total_ov = 0
    ai_ov = 0.0
    for w in pg_windows:
        ws = int(w.get("start_index") or 0)
        we = int(w.get("end_index") or 0)
        ov = max(0, min(p_end, we) - max(p_start, ws))
        if ov <= 0:
            continue
        lbl = str(w.get("label") or "")
        weight = 1.0 if lbl == "AI-Generated" else (0.5 if lbl == "AI-Assisted" else 0.0)
        total_ov += ov
        ai_ov += ov * weight
    if total_ov <= 0:
        return None
    return ai_ov / total_ov


def evaluate_runs_root(det: Any, runs_root: Path) -> Dict[str, Any]:
    run_dirs = _discover_runs_by_schema(runs_root)
    if not run_dirs:
        raise RuntimeError(f"No Pangram-scored run directories discovered under: {runs_root}")

    _, def_priors = det.resolve_calibration_profile("default")
    _, pg_priors = det.resolve_calibration_profile("pangram")

    per_dataset_summary: Dict[str, Any] = {}
    all_records: List[Dict[str, Any]] = []
    boundary_summaries: Dict[str, Any] = {}

    for idx, run_dir in enumerate(run_dirs):
        alias = f"Dataset {chr(65 + idx)}"
        cands_dir = run_dir / "candidates"
        seen_hashes: set[str] = set()
        run_records: List[Dict[str, Any]] = []
        n_full_docs = 0

        isolated_zero_ai_sections = 0
        stitched_flagged_docs = 0
        cross_boundary_windows_total = 0
        cross_boundary_windows_flagged = 0

        for jf in sorted(cands_dir.glob("*.json")):
            try:
                report = json.loads(jf.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not _is_pangram_score_report(report):
                continue

            txt_path = _resolve_doc_text_path(run_dir, str(report.get("file") or ""))
            if txt_path is None:
                continue
            text = txt_path.read_text(encoding="utf-8")
            doc_wc = det.count_words(text)
            pg = report["pangram"]
            pg_ai = float(pg.get("fraction_ai") or 0.0)
            pg_wins = pg.get("windows") or []
            paras = det.split_paragraphs(text)

            # Track schema-based cross-section boundary indicators without private filenames
            if doc_wc < 450 and pg_ai < 0.05 and len(pg_wins) >= 3:
                isolated_zero_ai_sections += 1
            if 450 <= doc_wc < 800 and pg_ai >= 0.40:
                stitched_flagged_docs += 1

            if doc_wc < 800:
                continue

            text_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if text_sha in seen_hashes:
                continue
            seen_hashes.add(text_sha)
            n_full_docs += 1

            for w in pg_wins:
                ws = int(w.get("start_index") or 0)
                we = int(w.get("end_index") or 0)
                touched = [p.index for p in paras if p.end_char > ws and p.start_char < we]
                if len(touched) >= 2:
                    cross_boundary_windows_total += 1
                    if str(w.get("label") or "") in ("AI-Generated", "AI-Assisted"):
                        cross_boundary_windows_flagged += 1

            saved_paras = {
                int(p["paragraph_id"]): p
                for p in (report.get("paragraphs") or [])
                if isinstance(p, dict) and "paragraph_id" in p
            }
            for p in paras:
                if not p.is_prose or det.count_words(p.text) < 15:
                    continue
                share = _paragraph_pangram_ai_share(p.start_char, p.end_char, pg_wins)
                if share is None or (0.10 < share < 0.70):
                    continue
                label = 1 if share >= 0.70 else 0
                sp = saved_paras.get(p.index, {})
                span_m = {
                    "rank1000plus_pct": sp.get("rank1000plus_pct", 0.0),
                    "ppl": sp.get("ppl"),
                }
                pred_risk = float(sp.get("predictability_risk") or 0.0)
                rec = _score_record(
                    det=det,
                    text=p.text,
                    label=label,
                    span_metrics=span_m,
                    pred_risk=pred_risk,
                    def_priors=def_priors,
                    pg_priors=pg_priors,
                )
                run_records.append(rec)
                all_records.append(rec)

        ds_summary = summarize_records(run_records)
        ds_summary["n_unique_full_docs"] = n_full_docs
        per_dataset_summary[alias] = ds_summary

        if isolated_zero_ai_sections > 0 or stitched_flagged_docs > 0 or cross_boundary_windows_total > 0:
            boundary_summaries[alias] = {
                "isolated_short_zero_ai_probes": isolated_zero_ai_sections,
                "stitched_multisection_flagged_docs": stitched_flagged_docs,
                "full_doc_cross_boundary_windows_total": cross_boundary_windows_total,
                "full_doc_cross_boundary_windows_flagged": cross_boundary_windows_flagged,
                "full_doc_cross_boundary_flag_rate": round(
                    cross_boundary_windows_flagged / cross_boundary_windows_total, 4
                ) if cross_boundary_windows_total else None,
            }

    return {
        "mode": "runs_root",
        "live_api_calls": 0,
        "n_datasets": len(per_dataset_summary),
        "datasets": per_dataset_summary,
        "combined": summarize_records(all_records),
        "cross_section_boundary": boundary_summaries,
    }


def format_markdown(summary: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append(f"# Offline Pangram Calibration Evaluation (`mode={summary['mode']}`, `live_api_calls={summary['live_api_calls']}`)")
    lines.append("")
    for ds_name, ds in summary.get("datasets", {}).items():
        lines.append(f"## {ds_name} (N={ds['n_total']}: flagged={ds['n_flagged']}, cleared={ds['n_cleared']})")
        lines.append("")
        lines.append("| Model / Profile | Threshold | ROC-AUC | Precision | Recall | FPR | F1 |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for m_name, m in ds["models"].items():
            auc_s = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "n/a"
            lines.append(
                f"| `{m_name}` | `{m['threshold']}` | {auc_s} | {m['precision']:.4f} | {m['recall']:.4f} | {m['fpr']:.4f} | {m['f1']:.4f} |"
            )
        az = ds["amber_zone"]
        lines.append("")
        lines.append(
            f"- Amber zone (`38 <= v0.5 < 62`, N={az['n_flagged_amber_38_61']}): "
            f"`v0.5`={az['v05_caught']}, `v0.6 default`={az['v06_default_caught']} "
            f"(`amber_warning`={az['v06_default_amber_warning_caught']}), "
            f"`v0.6 pangram`={az['v06_pangram_caught']}"
        )
        lines.append("")

    comb = summary.get("combined")
    if comb and len(summary.get("datasets", {})) > 1:
        lines.append(f"## Combined (N={comb['n_total']}: flagged={comb['n_flagged']}, cleared={comb['n_cleared']})")
        lines.append("")
        lines.append("| Model / Profile | Threshold | ROC-AUC | Precision | Recall | FPR | F1 |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for m_name, m in comb["models"].items():
            auc_s = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "n/a"
            lines.append(
                f"| `{m_name}` | `{m['threshold']}` | {auc_s} | {m['precision']:.4f} | {m['recall']:.4f} | {m['fpr']:.4f} | {m['f1']:.4f} |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="100% offline Pangram calibration & separation benchmark (0 live API calls)."
    )
    parser.add_argument(
        "--fixtures",
        type=str,
        default=None,
        help=f"Path to anonymized/synthetic fixtures JSON (default: {DEFAULT_FIXTURES_PATH}).",
    )
    parser.add_argument(
        "--runs-root",
        type=str,
        default=None,
        help="Optional local runs root containing saved Pangram-scored run directories (or set GAN_HUMANIZER_RUNS_ROOT).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON on stdout.",
    )
    args = parser.parse_args(argv)

    env_runs_root = os.environ.get("GAN_HUMANIZER_RUNS_ROOT", "").strip()
    explicit_runs_root = args.runs_root if args.runs_root is not None else (env_runs_root or None)

    det = _load_detector()

    if explicit_runs_root is not None:
        rr_path = Path(explicit_runs_root).expanduser()
        if not rr_path.exists() or not rr_path.is_dir():
            print(f"Error: --runs-root directory does not exist: {explicit_runs_root}", file=sys.stderr)
            return 1
        try:
            summary = evaluate_runs_root(det, rr_path)
        except Exception as exc:
            print(f"Error evaluating runs root: {exc}", file=sys.stderr)
            return 1
    else:
        fx_path = Path(args.fixtures).expanduser() if args.fixtures else DEFAULT_FIXTURES_PATH
        if not fx_path.is_file():
            print(f"Error: fixtures file does not exist: {fx_path}", file=sys.stderr)
            return 1
        summary = evaluate_fixtures(det, fx_path)

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(format_markdown(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
