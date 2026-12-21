#!/usr/bin/env python3
"""
Reproducible N=56 multi-cohort real-world benchmark for gan-humanizer.

Cohorts (strict 50/50 deterministic train/test split per cohort):
  1. human_academic (14 docs): pre-2022 published papers + Ghostbuster pre-2022 human essays
  2. human_esl      (14 docs): pre-2022 ELLIPSE non-native English student essays
  3. ai_multi       (24 docs): GPT-3.5-Turbo, GPT-4o, GPT-5.4-mini, Claude Sonnet 5.5,
                               Claude Haiku 5.5, Gemini 3.8 Flash
  4. gibberish       (4 docs): thesaurus-salad / broken-syntax anti-gaming traps

Also evaluates cross-detector transfer on our 3 Gemini 4 humanized pairs (v0 -> v2)
when `--include-humanized` is set.

External corpus text is cached in `/tmp/gan_humanizer_large_corpus` (never committed to git);
only provenance metadata (`benchmarks/sources_v2.md`) and aggregate metrics belong in the repo.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
DETECTOR_PATH = REPO_ROOT / "skills" / "gan-humanizer" / "scripts" / "ai_detector.py"
CACHE_DIR = Path("/tmp/gan_humanizer_large_corpus")
LOCAL_BENCH_ROOT = Path(os.environ.get("GAN_HUMANIZER_BENCH_ROOT", str(Path.cwd() / "gan_humanizer_benchmark")))


def _load_detector():
    spec = importlib.util.spec_from_file_location("ai_detector", DETECTOR_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ai_detector"] = mod
    spec.loader.exec_module(mod)
    return mod


def _fetch_json(url: str) -> Dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "gan-humanizer-benchmark/0.2"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _clean_text(text: str, max_words: int = 520) -> str:
    """Normalize line breaks cleanly and keep up to ~max_words at paragraph boundaries."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(paras) == 1 and "\n" in text:
        paras = [p.strip() for p in text.split("\n") if p.strip()]
    kept: List[str] = []
    wc = 0
    for p in paras:
        pw = len(p.split())
        if kept and wc + pw > max_words:
            break
        kept.append(p)
        wc += pw
    return "\n\n".join(kept)


GIBBERISH_TRAPS = [
    (
        "gib_01",
        "Thesaurus-salad philosophy trap #1",
        "Perambulating through ontological quagmires necessitates bifurcated epistemic scaffolding whereby "
        "axiomatic syllogisms transmogrify erstwhile mundane postulates into incandescent hyperboles. "
        "Concomitantly, recalcitrant interlocutors brandish nebulous sophistry, obfuscating tautological "
        "substrates whilst galvanic presuppositions oscillate tumultuously beneath diaphanous veneers.\n\n"
        "Heretofore, prodigious ratiocination eclipses perfunctory empiricism whenever labyrinthine "
        "paradigms coalesce amidst vertiginous dialectical vortices. Unfettered abstractions reverberate "
        "capriciously, precipitating iridescent paradoxes that discombobulate orthodox hermeneutics.",
    ),
    (
        "gib_02",
        "Thesaurus-salad CS/ML trap #2",
        "Stochastic tensorial contraptions orchestrate subterranean hyperplanes via effervescent "
        "backpropagated convolutions that transmute noisy lattices into kaleidoscopic manifolds. "
        "Subsequently, adversarial discriminators scrutinize phantom artifacts with perspicacious "
        "alacrity, banishing erratic oscillations throughout labyrinthine optimization basins.\n\n"
        "Nevertheless, overparameterized architectures sporadically succumb toward cataclysmic "
        "collapse whenever capricious step sizes destabilize fragile Jacobian eigenvalues across "
        "multimodal benchmark compendiums and heterogeneous calibration matrices.",
    ),
    (
        "gib_03",
        "Broken-syntax word-salad trap #3",
        "Algorithmic justice bucket sideways umbrella reasoning across municipal courts quickly "
        "forgotten pencil trajectories whenever predictive metrics tumble backward through wooden "
        "statutes. Observers measuring quarterly ladders rarely noticed transparent keyboards voting "
        "silently inside procedural basements.\n\n"
        "Therefore, statutory anchors evaporate diagonally beside cafeteria transcripts while "
        "empirical thermometers argue furiously about constitutional umbrellas and velvet "
        "jurisdiction timetables across provincial archives.",
    ),
    (
        "gib_04",
        "Over-synonymized biology trap #4",
        "Microbial symbioses meander quizzically along intestinal promenades, concocting baroque "
        "metabolite symphonies that bewilder sedentary leukocytes and galvanize slumbering "
        "epithelial ramparts. Perturbations wrought via capricious antimicrobial elixirs shatter "
        "delicate ecological tapestries into splintered taxonomic archipelagos.\n\n"
        "Consequently, longitudinal metagenomic chronicles unmask furtive cross-feeding coalitions "
        "whispering biochemical riddles amidst turbulent luminal currents and ephemeral mucin citadels.",
    ),
]


def build_corpus(force_refetch: bool = False) -> List[Dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = CACHE_DIR / "corpus_manifest.json"
    if manifest_path.exists() and not force_refetch:
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    docs: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Cohort 1: Pre-2022 Native/Published Human Academic (14 docs)
    # ------------------------------------------------------------------
    human_acad: List[Dict[str, Any]] = []
    local_humans = [
        ("human_pub_01_sep", "SEP 2019/2020 Nelkin Moral Luck", LOCAL_BENCH_ROOT / "corpus" / "human_01_philosophy.md"),
        ("human_pub_02_iclr", "ICLR 2020 Holtzman et al.", LOCAL_BENCH_ROOT / "corpus" / "human_02_cs_ml.md"),
        ("human_pub_03_plos", "PLOS ONE 2019 Miller et al.", LOCAL_BENCH_ROOT / "corpus" / "human_03_social_bio.md"),
    ]
    for doc_id, src, p in local_humans:
        if p.exists():
            human_acad.append(
                {
                    "id": doc_id,
                    "cohort": "human_academic",
                    "ground_truth": "human",
                    "generator": "human_published_pre2022",
                    "source": src,
                    "text": p.read_text(encoding="utf-8").strip(),
                }
            )

    gb_human_rows = _fetch_json(
        "https://datasets-server.huggingface.co/rows"
        "?dataset=chekahchek/ai6127-ghostbuster&config=default&split=test&offset=300&length=60"
    )["rows"]
    for item in gb_human_rows:
        if len(human_acad) >= 14:
            break
        row = item["row"]
        if row.get("labels") != "human" or row.get("domains") != "essay":
            continue
        cleaned = _clean_text(row["texts"], max_words=480)
        wc = len(cleaned.split())
        if wc >= 230 and cleaned.count("\n\n") >= 1:
            human_acad.append(
                {
                    "id": f"human_gb_{item['row_idx']}",
                    "cohort": "human_academic",
                    "ground_truth": "human",
                    "generator": "human_essay_pre2022",
                    "source": f"HF chekahchek/ai6127-ghostbuster test idx={item['row_idx']} (essay/human)",
                    "text": cleaned,
                }
            )
    for i, d in enumerate(human_acad):
        d["split"] = "train" if (i % 2 == 0) else "test"
    docs.extend(human_acad)

    # ------------------------------------------------------------------
    # Cohort 2: Pre-2022 ESL (Non-Native) Human Student Essays (14 docs)
    # ------------------------------------------------------------------
    human_esl: List[Dict[str, Any]] = []
    ell_rows = _fetch_json(
        "https://datasets-server.huggingface.co/rows"
        "?dataset=tcapelle/feedback-prize-english-language-learning-fluency&config=default&split=train&offset=0&length=60"
    )["rows"]
    for item in ell_rows:
        if len(human_esl) >= 14:
            break
        row = item["row"]
        cleaned = _clean_text(row["full_text"], max_words=480)
        wc = len(cleaned.split())
        if wc >= 240 and cleaned.count("\n\n") >= 2:
            human_esl.append(
                {
                    "id": f"human_esl_{item['row_idx']}",
                    "cohort": "human_esl",
                    "ground_truth": "human",
                    "generator": "human_esl_pre2022",
                    "source": (
                        f"HF tcapelle/feedback-prize-english-language-learning-fluency "
                        f"train idx={item['row_idx']} (text_id={row.get('text_id')})"
                    ),
                    "text": cleaned,
                }
            )
    for i, d in enumerate(human_esl):
        d["split"] = "train" if (i % 2 == 0) else "test"
    docs.extend(human_esl)

    # ------------------------------------------------------------------
    # Cohort 3: Multi-Family Real Online AI Essays (24 docs)
    # ------------------------------------------------------------------
    ai_docs: List[Dict[str, Any]] = []

    # 3a. GPT-3.5-Turbo (4 docs from Ghostbuster essay/gpt)
    gb_ai_rows = _fetch_json(
        "https://datasets-server.huggingface.co/rows"
        "?dataset=chekahchek/ai6127-ghostbuster&config=default&split=test&offset=0&length=40"
    )["rows"]
    gpt35_picked = 0
    for item in gb_ai_rows:
        if gpt35_picked >= 4:
            break
        row = item["row"]
        if row.get("labels") != "gpt" or row.get("domains") != "essay":
            continue
        cleaned = _clean_text(row["texts"], max_words=480)
        if len(cleaned.split()) >= 230 and cleaned.count("\n\n") >= 2:
            ai_docs.append(
                {
                    "id": f"ai_gpt35_{item['row_idx']}",
                    "cohort": "ai_multi",
                    "ground_truth": "ai",
                    "generator": "gpt-3.5-turbo",
                    "source": f"HF chekahchek/ai6127-ghostbuster test idx={item['row_idx']} (essay/gpt)",
                    "text": cleaned,
                }
            )
            gpt35_picked += 1

    # 3b. Sakana AI Scientist GPT-4o paper (1 doc if present locally)
    local_ai02 = LOCAL_BENCH_ROOT / "corpus" / "ai_02.md"
    if local_ai02.exists():
        ai_docs.append(
            {
                "id": "ai_gpt4o_sakana",
                "cohort": "ai_multi",
                "ground_truth": "ai",
                "generator": "gpt-4o",
                "source": "Sakana AI Scientist (arXiv:2408.06292) GAN-Enhanced Diffusion Related Work",
                "text": local_ai02.read_text(encoding="utf-8").strip(),
            }
        )

    # 3c. DropSlop modern frontier models (claude-sonnet-5-5, claude-haiku-5-5, gpt-5.4-mini, gemini-3.8-flash)
    ds_rows = _fetch_json(
        "https://datasets-server.huggingface.co/rows"
        "?dataset=dropslop/ai-tells-student-essays&config=ai_essays&split=train&offset=0&length=100"
    )["rows"]
    quotas = {
        "gpt-5.4-mini": 5,
        "claude-sonnet-5-5": 5,
        "claude-haiku-5-5": 4,
        "gemini-3.8-flash": 5,
    }
    counts = {k: 0 for k in quotas}
    for item in ds_rows:
        row = item["row"]
        m = row.get("model", "")
        if m not in quotas or counts[m] >= quotas[m]:
            continue
        cleaned = _clean_text(row["text"], max_words=480)
        if len(cleaned.split()) >= 250 and cleaned.count("\n\n") >= 2:
            ai_docs.append(
                {
                    "id": f"ai_{m.replace('.', '_')}_{item['row_idx']}",
                    "cohort": "ai_multi",
                    "ground_truth": "ai",
                    "generator": m,
                    "source": (
                        f"HF dropslop/ai-tells-student-essays ai_essays idx={item['row_idx']} "
                        f"(model={m}, prompt={row.get('prompt_name')})"
                    ),
                    "text": cleaned,
                }
            )
            counts[m] += 1

    # Split per generator model evenly into train/test so both splits share every model family
    per_gen_idx: Dict[str, int] = {}
    for d in ai_docs:
        g = d["generator"]
        k = per_gen_idx.get(g, 0)
        d["split"] = "train" if (k % 2 == 0) else "test"
        per_gen_idx[g] = k + 1
    docs.extend(ai_docs)

    # ------------------------------------------------------------------
    # Cohort 4: Gibberish Traps (4 docs)
    # ------------------------------------------------------------------
    for i, (gid, src, gtxt) in enumerate(GIBBERISH_TRAPS):
        docs.append(
            {
                "id": gid,
                "cohort": "gibberish",
                "ground_truth": "gibberish",
                "generator": "synthetic_gibberish",
                "source": src,
                "split": "train" if (i % 2 == 0) else "test",
                "text": gtxt,
            }
        )

    manifest_path.write_text(json.dumps(docs, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write sanitized provenance file into repo (no verbatim third-party text)
    prov_lines = [
        "# Large-Scale Benchmark Corpus Provenance (v0.2)",
        "",
        f"Total documents: **{len(docs)}** (deterministic 50/50 train/test split within each cohort and AI model family).",
        "",
        "| ID | Cohort | Split | Generator / Origin | Words | Source Reference |",
        "| :--- | :--- | :---: | :--- | ---: | :--- |",
    ]
    for d in docs:
        prov_lines.append(
            f"| `{d['id']}` | `{d['cohort']}` | `{d['split']}` | `{d['generator']}` | "
            f"{len(d['text'].split())} | {d['source']} |"
        )
    (REPO_ROOT / "benchmarks" / "sources_v2.md").write_text("\n".join(prov_lines) + "\n", encoding="utf-8")
    return docs


def run_eval(args: argparse.Namespace) -> None:
    det = _load_detector()
    docs = build_corpus(force_refetch=args.refetch)

    if args.split != "all":
        target_docs = [d for d in docs if d["split"] == args.split]
    else:
        target_docs = docs

    print(f"Loaded {len(target_docs)} documents (split={args.split}). Loading MLX detector...", file=sys.stderr)
    mlx_engine = det.MLXDetectorEngine()
    cls_engine = det.RoBERTaClassifierEngine() if args.cross_check else None

    thresholds = dict(det.DEFAULT_THRESHOLDS)
    results: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for idx, d in enumerate(target_docs, start=1):
        rep = mlx_engine.analyze_text(d["text"], thresholds=thresholds)
        cc = (
            cls_engine.evaluate_document(
                d["text"],
                mlx_overall_verdict=rep["overall_verdict"],
                min_words=int(thresholds["min_words_for_verdict"]),
            )
            if cls_engine is not None
            else None
        )
        doc_m = rep["document"]
        prose_paras = [p for p in rep["paragraphs"] if p["is_prose"] and p["verdict"] != "SKIP"]
        entry = {
            "id": d["id"],
            "cohort": d["cohort"],
            "ground_truth": d["ground_truth"],
            "generator": d["generator"],
            "split": d["split"],
            "word_count": doc_m["word_count"],
            "mlx_overall": rep["overall_verdict"],
            "mlx_doc": doc_m["verdict"],
            "mlx_risk": doc_m["ai_risk_score"],
            "ppl": doc_m["ppl"],
            "base_ppl": doc_m["base_ppl"],
            "bino": doc_m["binoculars_score"],
            "top10": doc_m["top10_pct"],
            "rank1000p": doc_m["rank1000plus_pct"],
            "ppl_std": doc_m["sentence_ppl_std"],
            "hot_paras": len(rep["hot_paragraphs"]),
            "total_paras": len(prose_paras),
            "para_metrics": [
                {
                    "id": p["paragraph_id"],
                    "verdict": p["verdict"],
                    "ppl": p["ppl"],
                    "bino": p["binoculars_score"],
                    "top10": p["top10_pct"],
                    "rank1000p": p["rank1000plus_pct"],
                    "ppl_std": p["sentence_ppl_std"],
                    "risk": p["ai_risk_score"],
                }
                for p in prose_paras
            ],
            "roberta_doc_prob": cc["document_ai_prob"] if cc else None,
            "roberta_verdict": cc["classifier_verdict"] if cc else None,
            "roberta_flagged_paras": len(cc["flagged_paragraphs"]) if cc else None,
            "agreement": cc["agreement"] if cc else None,
        }
        results.append(entry)
        if idx % 10 == 0 or idx == len(target_docs):
            print(f"  Scored {idx}/{len(target_docs)} ({time.perf_counter()-t0:.1f}s)", file=sys.stderr)

    # Optional: cross-check our 3 existing Gemini 4 humanized pairs (v0 -> v2)
    humanized_results: List[Dict[str, Any]] = []
    if args.include_humanized:
        pairs = [
            (
                "ai_01_bhagavad_gita",
                LOCAL_BENCH_ROOT / "runs" / "ai_01_bhagavad_gita" / "versions" / "v0.md",
                LOCAL_BENCH_ROOT / "runs" / "ai_01_bhagavad_gita" / "versions" / "v2.md",
            ),
            (
                "ai_02_gan_diffusion",
                LOCAL_BENCH_ROOT / "runs" / "ai_02_gan_diffusion" / "versions" / "v0.md",
                LOCAL_BENCH_ROOT / "runs" / "ai_02_gan_diffusion" / "versions" / "v2.md",
            ),
            (
                "ai_03_facs_gemini38",
                LOCAL_BENCH_ROOT / "hardening_verify" / "run_ai_03" / "versions" / "v0.md",
                LOCAL_BENCH_ROOT / "hardening_verify" / "run_ai_03" / "versions" / "v2.md",
            ),
        ]
        for name, p_v0, p_v2 in pairs:
            if not (p_v0.exists() and p_v2.exists()):
                continue
            row_out: Dict[str, Any] = {"name": name}
            for tag, p in [("v0", p_v0), ("v2", p_v2)]:
                txt = p.read_text(encoding="utf-8")
                rep = mlx_engine.analyze_text(txt, thresholds=thresholds)
                cc = (
                    cls_engine.evaluate_document(
                        txt,
                        mlx_overall_verdict=rep["overall_verdict"],
                        min_words=int(thresholds["min_words_for_verdict"]),
                    )
                    if cls_engine is not None
                    else None
                )
                row_out[tag] = {
                    "mlx_overall": rep["overall_verdict"],
                    "mlx_risk": rep["document"]["ai_risk_score"],
                    "ppl": rep["document"]["ppl"],
                    "bino": rep["document"]["binoculars_score"],
                    "top10": rep["document"]["top10_pct"],
                    "rank1000p": rep["document"]["rank1000plus_pct"],
                    "roberta_doc_prob": cc["document_ai_prob"] if cc else None,
                    "roberta_verdict": cc["classifier_verdict"] if cc else None,
                    "roberta_flagged_paras": cc["flagged_paragraphs"] if cc else None,
                    "agreement": cc["agreement"] if cc else None,
                }
            humanized_results.append(row_out)

    out_payload = {
        "split": args.split,
        "thresholds": thresholds,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "results": results,
        "humanized_transfer": humanized_results,
    }
    out_file = CACHE_DIR / f"eval_results_{args.split}.json"
    out_file.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print crisp summary to stdout
    print(f"\n=== Summary (split={args.split}, N={len(results)}, time={out_payload['elapsed_seconds']}s) ===")
    for cohort in ["human_academic", "human_esl", "ai_multi", "gibberish"]:
        sub = [r for r in results if r["cohort"] == cohort]
        if not sub:
            continue
        n = len(sub)
        mlx_rej_gate = sum(1 for r in sub if r["mlx_overall"] == "REJECT_AI")
        mlx_rej_doc = sum(1 for r in sub if r["mlx_doc"] == "REJECT_AI")
        mlx_gib = sum(1 for r in sub if r["mlx_overall"] == "REJECT_GIBBERISH")
        rob_rej = sum(1 for r in sub if r["roberta_verdict"] == "REJECT_AI") if args.cross_check else 0
        rob_doc_rej = sum(1 for r in sub if (r["roberta_doc_prob"] or 0.0) >= 0.5) if args.cross_check else 0
        ppls = [r["ppl"] for r in sub if r["ppl"] is not None]
        t10s = [r["top10"] for r in sub if r["top10"] is not None]
        print(
            f"  {cohort:<15} N={n:2d} | MLX gate REJECT_AI={mlx_rej_gate:2d}/{n} (doc={mlx_rej_doc:2d}/{n}, gib={mlx_gib:2d}/{n}) "
            f"| RoBERTa gate={rob_rej:2d}/{n} (doc={rob_doc_rej:2d}/{n}) "
            f"| median PPL={sorted(ppls)[len(ppls)//2]:5.2f}, median Top10={sorted(t10s)[len(t10s)//2]:5.1f}%"
        )

    if humanized_results:
        print("\n=== Cross-Detector Transfer on Gemini 4 Humanized Drafts (v0 -> v2) ===")
        for h in humanized_results:
            v0, v2 = h["v0"], h["v2"]
            print(
                f"  {h['name']:<22} | v0: MLX={v0['mlx_overall']} (risk={v0['mlx_risk']}) / RoBERTa={v0['roberta_verdict']} (p={v0['roberta_doc_prob']}) "
                f"-> v2: MLX={v2['mlx_overall']} (risk={v2['mlx_risk']}, ppl={v2['ppl']}) / RoBERTa={v2['roberta_verdict']} (p={v2['roberta_doc_prob']}, flagged={v2['roberta_flagged_paras']})"
            )
    print(f"\nSaved raw JSON to: {out_file}")


def main() -> int:
    ap = argparse.ArgumentParser(description="N=56 multi-cohort train/test benchmark for gan-humanizer.")
    ap.add_argument("--split", choices=("train", "test", "all"), default="all")
    ap.add_argument("--cross-check", action="store_true", help="Also run RoBERTa AI classifier.")
    ap.add_argument("--include-humanized", action="store_true", help="Also score the 3 Gemini 4 v0->v2 drafts.")
    ap.add_argument("--refetch", action="store_true", help="Force re-fetching corpus from HuggingFace.")
    args = ap.parse_args()
    run_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
