# GAN Humanizer

An **AI-detection-first GAN + RSI humanization workflow and offline Apple Silicon MLX next-token predictability detector**, packaged as an Agent Skill (`~/.agents/skills/gan-humanizer`) and standalone Python CLI.

Instead of doing a single lazy rewrite and hoping it sounds less robotic, `gan-humanizer` **v0.6.0** pairs a **two-axis local discriminator** (Axis 1: dual-model Binoculars + analytical Fast-DetectGPT conditional curvature `fast_detect_z` + Perplexity + GLTR token-rank bands + burstiness + anti-gibberish ceiling; Axis 2: domain-general AI-revised & Pangram-aligned stylometric risk `ai_revised_risk` / `pangram_alignment_risk` with `--calibration-profile default|pangram`), **multi-model cross-detector voting with Sample FPR Sanity Guard** (`compare --cross-check` supporting RoBERTa, DeBERTa, and Desklib), and **optional cost-capped, SHA-256 cached, targeted Pangram probing** (`--pangram-probe`) with **Best-of-3 de-compressed rewriting**, **cross-paragraph restructuring** (Step 4.6), and an **isolated Two-Tier Fidelity judge** that locks every substantive claim, warrant, attribution, and citation while allowing AI structural filler to be cut.

---

## How It Works

```text
v0 (Input Text)
 │  Step 0: Split warrants.md into Frozen Substance (100% kept) vs. AI Structural Filler (cuttable)
 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Bounded GAN + RSI Loop (Default: max 4 rounds)                         │
│                                                                         │
│  1. Local MLX Detector Hard Gate (ai_detector.py score)                 │
│     • Scores every paragraph & sliding window on Apple Silicon (~1.2s)  │
│     • Rejects AI-predictable hot zones (REJECT_AI) AND gibberish /      │
│       thesaurus salad (REJECT_GIBBERISH, >1000-rank ceiling)            │
│     • Flags amber-zone paragraphs (amber_warning, 38–61 risk), lexical  │
│       & RoBERTa/Turnitin-sensitive syntax_*/turnitin_* tells            │
│     • Leaves PASS paragraphs untouched                                  │
│                                                                         │
│  2. Hot-Zone Best-of-3 Rewriting (Gemini 4 — plain SVO academic prose)  │
│     • Targets ai_revised_risk < 35.0, long_sent_ratio <= 0.30,          │
│       short4_ratio >= 0.46, nom_ratio <= 0.05, commas_per_sent >= 1.2   │
│     • Breaks cross-section transition uniformity & cuts AI filler       │
│     • Variant A: Logic / clause inversion                               │
│     • Variant B: High density + clustered burstiness                    │
│     • Variant C: Non-default accurate verbs + stripped connectives      │
│                                                                         │
│  3. Joint MLX + RoBERTa Selection + Two-Tier Fidelity Gate              │
│     • ai_detector.py compare --doc <current> --paragraph <k>            │
│       --cross-check ranks all 3 variants jointly (~1.1s MLX + ~0.15s    │
│       RoBERTa MPS), prioritizing both_pass and < 35.0 amber exit        │
│     • Optional --pangram-probe probes only cooled recommended winners   │
│       with SHA-256 caching + hard --pangram-budget caps                 │
│     • Isolated D_fidelity audits against Frozen Substance only          │
│     • Non-destructive RSI versioning (v0, v1, v2...) + ledger.md        │
│                                                                         │
│  4. Step 4.5 Amber/Lexical Sweep + Step 4.6 Restructuring Pass          │
│     • Step 4.5 clears residual tells, amber_warning, & boundary echoes  │
│     • Step 4.6 triggers on trusted mlx_only_pass: merges/splits         │
│       paragraphs & reorders threads under full-doc D_fidelity audit     │
│     • Full-document --pangram reserved strictly for final verification  │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Requirements

- **macOS on Apple Silicon (`arm64`)** (uses [MLX / `mlx-lm`](https://github.com/ml-explore/mlx-lm) for fast offline logprob scoring and PyTorch MPS for optional RoBERTa cross-checking)
- **Python 3.10+**
- Disk cache on first run:
  - Default `--preset fast` MLX model pair (~1.76 GB): `mlx-community/Qwen2.5-1.5B-Instruct-4bit` + `mlx-community/Qwen2.5-1.5B-4bit`
  - Optional `--cross-check` heterogeneous RoBERTa classifier (~499 MB): `fakespot-ai/roberta-base-ai-text-detection-v1`

---

## Quick Install

```bash
git clone https://github.com/Keiyui0521/gan-humanizer.git
cd gan-humanizer
chmod +x install.sh
./install.sh
```

`install.sh` copies `skills/gan-humanizer` to `~/.agents/skills/gan-humanizer`, creates an isolated virtual environment at `~/.agents/skills/gan-humanizer/.venv`, installs `mlx-lm`, and verifies `ai_detector.py --help`.

---

## Usage

### 1. As an Agent Skill (Antigravity / Codex / Skills-compatible agents)

Once installed in `~/.agents/skills/gan-humanizer/`, invoke it directly in chat:

```text
Use gan-humanizer on @draft.md (max 4 rounds).
```

Optional: pass a short excerpt of your own writing so the detector auto-calibrates thresholds and computes `stylometric_distance`:

```text
Use gan-humanizer on @draft.md calibrated with @my_writing_sample.md.
```

### 2. Standalone Local Detector CLI

```bash
DETECTOR_PY="$HOME/.agents/skills/gan-humanizer/.venv/bin/python"
DETECTOR_SCRIPT="$HOME/.agents/skills/gan-humanizer/scripts/ai_detector.py"

# Score a document + independent RoBERTa cross-family check
"$DETECTOR_PY" "$DETECTOR_SCRIPT" score --file essay.md --cross-check --json

# Score with the stricter Pangram-calibrated profile (max_ai_revised_risk=44.0, sweet_spot_ppl_max=25.0)
"$DETECTOR_PY" "$DETECTOR_SCRIPT" score --file essay.md --calibration-profile pangram --cross-check --json

# Score calibrated against your own writing sample (also emits stylometric_distance)
"$DETECTOR_PY" "$DETECTOR_SCRIPT" score --file essay.md --sample my_sample.md --json

# Rank Best-of-3 rewrites jointly on MLX + RoBERTa with O(1) capped left context (~1.1s MLX + ~0.15s MPS RoBERTa)
"$DETECTOR_PY" "$DETECTOR_SCRIPT" compare \
  --doc essay.md --paragraph 2 \
  --candidates candA.txt candB.txt candC.txt \
  --calibration-profile pangram --cross-check --max-prefix-tokens 512 --json

# Optional stronger 3B model pair
"$DETECTOR_PY" "$DETECTOR_SCRIPT" score --file essay.md --preset strong --json

# Optional cost-aware targeted Pangram probe (only hot/amber/window segments, SHA-256 cached, budget-capped)
"$DETECTOR_PY" "$DETECTOR_SCRIPT" score \
  --file essay.md --calibration-profile pangram \
  --pangram-probe --pangram-scope auto --pangram-max-targets 3 \
  --pangram-budget 5 --pangram-budget-file run_pangram_budget.json --json

# Strictly opt-in full-document Pangram check (reserve for final verification only)
"$DETECTOR_PY" "$DETECTOR_SCRIPT" score --file essay.md --pangram --json
```

### 3. Running Automated Tests & Offline Benchmarks

```bash
# Fast zero-model unit & regression tests (0 MLX / 0 live Pangram API calls)
"$HOME/.agents/skills/gan-humanizer/.venv/bin/python" -m pytest tests/ -m "not mlx" -v

# Full suite including live MLX & RoBERTa --cross-check tests (0 live Pangram API calls)
"$HOME/.agents/skills/gan-humanizer/.venv/bin/python" -m pytest tests/ -v

# Reproducible 100% offline Pangram calibration evaluation on synthetic fixtures (0 live API calls)
"$HOME/.agents/skills/gan-humanizer/.venv/bin/python" benchmarks/eval_pangram_offline.py --json

# Evaluate local saved Pangram-scored run directories offline (path passed via CLI/env only)
"$HOME/.agents/skills/gan-humanizer/.venv/bin/python" benchmarks/eval_pangram_offline.py --runs-root "$GAN_HUMANIZER_RUNS_ROOT" --json
```

---

## What's New in v0.7.0 (Heterogeneous Local 12B Generator + Frontier `D_fidelity` Split)

Real-world Turnitin evaluation across multiple same-model rewriting rounds exposed a fundamental ceiling: when a frontier LLM rewrites its own prose via prompting alone, even removing every surface tell and passing local/Pangram checks can plateau around `55%–58%` (`AI-revised`) because the tokens remain on the same RLHF manifold. `v0.7.0` breaks that ceiling by decoupling **generation** from **fidelity verification**:

1. **New Local Heterogeneous Generator CLI (`scripts/local_rewriter.py`)**: Wraps `llama.cpp`'s `llama-server` (Apple Silicon Metal GPU) + **`jialinyyzz/humanizer`** (`humanizer-12b-Q4_K_M.gguf` default for 16 GB Macs, `Q8_0` for 32 GB+) using its exact non-chat `/completion` prompt (`prompt_format.json`) and official sampling (`temperature=1.0`, `top_p=0.95`, `top_k=0`, `min_p=0`, `repeat_penalty=1.0`), with automatic CJK language-drift retry, `--paragraphs` hot-zone targeting, `--variants 3` Best-of-3 sampling, and automatic preservation of `#` headings and `## References`.
2. **Strict Role Split in `SKILL.md`**: Routes prose generation through the independent local 12B weight and restricts the frontier LLM strictly to **`D_fidelity` verification + minimal surgical quote/citation/grammar restoration** (explicitly forbidding re-polishing local-rewriter prose back into smooth frontier-LLM cadence).
3. **Offline Unit Test Suite (`tests/test_local_rewriter.py`)**: Verifies prompt assembly, `## References` exclusion, targeted `--paragraphs` rewriting, language-drift retry, and `--dry-run` CLI behavior with zero live model or API calls.

```bash
# Rewrite only flagged paragraphs (e.g., P2, P4, P8) with local 12B humanizer via llama.cpp
"$HOME/.agents/skills/gan-humanizer/.venv/bin/python" \
  "$HOME/.agents/skills/gan-humanizer/scripts/local_rewriter.py" \
  --input essay.md --output essay_rewritten.md \
  --paragraphs 2,4,8 --auto-server --json
```

---

## What's New in v0.6.0 (Offline Pangram Mining + Cost-Aware Probing)

Offline analysis of two saved Pangram v4.1 iterative datasets (`N = 483` scored paragraphs + `25` isolated section probes vs. stitched full documents; `0` live API calls) revealed why `v0.5.0`'s `62.0` cutoff missed `90.3%` of Pangram-flagged paragraphs — almost all sitting in a `38–61` "amber zone" — and why isolated section probes at `0%` AI still triggered cross-boundary sliding-window flags when stitched into a full essay. `v0.6.0` closes both gaps:

1. **5 New Pangram-Mined Stylometric Features + `pangram_alignment_risk`**: `compute_ai_revised_metrics()` adds `short4_ratio` (`<= 4`-char author words), `nom_ratio` (`-tion/-sion/-ment/-ness/-ity/-ance/-ence` nominalizations), `first_person_rate` (`I/we/my/our/me/us`), `commas_per_sent`, and `long_sent_ratio` (`>= 30`-word sentences), blending them into `ai_revised_risk` and exposing `pangram_alignment_risk` plus informational `amber_warning` (`>= 42.0` on `PASS` paragraphs, tagging `pangram_amber_risk`).
2. **`--calibration-profile default|pangram`**: Preserves exact `v0.5.0` thresholds in `default` (`max_ai_revised_risk = 62.0`, `0.0000` FPR) while adding `--calibration-profile pangram` (`max_ai_revised_risk = 44.0`, `sweet_spot_ppl_max = 25.0`, tighter priors), raising combined recall **3.72×** (`0.0971 -> 0.3617`) and capturing **`75 / 78` (`96.2%`)** of amber-zone flagged paragraphs (`benchmarks/pangram_calibration_report.md`).
3. **Cost-Capped, SHA-256 Cached, Targeted `--pangram-probe`**:
   - `execute_pangram_request()` checks a per-`(model, text)` SHA-256 disk cache (`~/.cache/gan-humanizer/pangram_cache`) **before** API key lookup or budget consumption (`0` HTTP calls / `0` budget on cache hits).
   - `PangramBudgetTracker` enforces `--pangram-budget` (default `5`) and optional `--pangram-budget-file` with fail-closed corruption handling and pre-dispatch incrementation.
   - `score --pangram-probe` targets only hot paragraphs or cross-boundary windows (`--pangram-scope auto|paragraph|window`, `--pangram-targets`, `--pangram-max-targets`, making `0` API calls on clean documents), `compare --pangram-probe` probes only a cooled `recommended` winner, and `--pangram-log-file` records privacy-safe metadata (`sha256`, counts, budget) with zero essay text or API keys.
4. **Updated Rewriting Guidance (`SKILL.md`) & Reproducible Offline Benchmark**: Enforces `ai_revised_risk < 35.0`, `long_sent_ratio <= 0.30`, `short4_ratio >= 0.46`, `nom_ratio <= 0.05`, `commas_per_sent >= 1.2`, natural first-person/epistemic stance, and cross-section transition diversity, backed by `benchmarks/eval_pangram_offline.py` and `benchmarks/pangram_offline_fixtures.json`.
5. **Baseline Integrity Erratum**: Added an explicit R4 erratum to [`benchmarks/v05_turnitin_gap_analysis.md`](benchmarks/v05_turnitin_gap_analysis.md) confirming `h1` and `h2` are excluded from all `v0.6.0+` calibration and human baseline data.

---

## What's New in v0.5 (Two-Axis Detection, Fast-DetectGPT Curvature & Sample FPR Sanity Guard)

Empirical error analysis on citation-heavy analytic philosophy revealed why `v0.4` still missed proprietary *AI-generated and AI-revised* flags even when local Qwen Binoculars, `fakespot-ai/roberta`, and `desklib/deberta-v3-large` scored near `0.0`: aggressive compression Goodharted local PPL upward while depleting function words, auxiliaries, determiners, and natural pronoun openers, and open-source sequence classifiers inverted (`0.52–0.99` false positives) on real student prose. `v0.5.0` rebuilds the stack from first principles:

1. **Analytical Fast-DetectGPT Conditional Curvature (`fast_detect_z` & `self_curvature_z`)**: Computed analytically inside `MLXDetectorEngine._score_tokens()` in the same vocab block loop with zero extra forward passes (gracefully `None` in `--single-model` mode or when `token_count < 4` / `var <= 1e-9`).
2. **Domain-General Axis 2 (`ai_revised_risk` & `stylometrics`)**: Strips verbatim double-quoted spans and narrow citation parentheticals to measure author-prose `func_ratio`, `aux_ratio`, `det_ratio`, `hedge_ratio`, `mean_word_len`, `consec_long_ratio`, `hyphen_per_sent`, `pron_opener_rate`, `sub_opener_rate`, `sent_len_cv`, and 3 AI-revised discourse tells (`turnitin_binary_contrast`, `turnitin_rule_of_three`, `turnitin_gerund_subject`, plus `turnitin_func_deficit` and `turnitin_overcooked_jagged`). `classify_metrics()` enforces both axes (`ai_risk_score = max(predictability_risk, ai_revised_risk)`).
3. **Upgraded `SequenceClassifierEngine` (`DesklibAIDetectionModel` + Multi-Model Ensemble + Sample FPR Guard)**: Natively loads `desklib/ai-text-detector-v1.01` (`nn.Module` mean-pooling + `safetensors`), averages comma-separated `--classifier-model A,B` ensembles, and runs a **Sample FPR Sanity Guard** when `--sample` is active (`sample_fpr_warning`, `effective_agreement: "both_pass_trusted"`, disabling classifier regression vetoes and Step 4.6 deadlocks when a classifier false-flags the user's own human sample).
4. **Quote- & Citation-Aware `split_sentences()` + `--calibration-file`**: Tracks double-quote state strictly per paragraph so `...way!” (p. 442).` never produces 2-word fragments, and accepts optional `--calibration-file <path.json>` threshold/prior overrides.
5. **De-Compression Rewriting Protocol (`SKILL.md`)**: Restores finite clauses, ordinary auxiliaries, determiners, hedges, natural pronoun/subordinate openers, and `sent_len_cv >= 0.35` rhythm inside the `13–24` PPL human sweet spot.

---

## What's New in v0.4 (Turnitin-Calibrated AI-Revised Defense & Anti-Goodharting)

Real-world Turnitin evaluation on citation-heavy analytic philosophy revealed a subtle failure mode in open-source detectors (including Qwen2.5 MLX Binoculars, `fakespot-ai/roberta-base-ai-text-detection-v1`, and even 1.7 GB DeBERTa-v3-large): aggressively compressing prose into high-PPL (`30–47`), aphoristic punchlines **Goodharts** local token-predictability scores down to `0.0%` while actively triggering Turnitin's proprietary *AI-generated and AI-revised* classifier. v0.4 closes this gap:

1. **6 Turnitin-Calibrated `turnitin_*` Discourse Tells**: `detect_lexical_tells()` and `analyze_text()` now flag `turnitin_rhetorical_opener`, `turnitin_coined_hyphen`, `turnitin_metaphor`, `turnitin_appositive_colon`, `turnitin_epigram_antithesis`, and `turnitin_overcooked_compression` (`ppl > sweet_spot_ppl_max`), with zero false positives on natural human baseline prose.
2. **Anti-Goodharting Ranking Penalty in `compare`**: `_rank_key()` now penalizes `turnitin_*` / `lexical_tells` alongside `sweet_spot_ppl_max` over-cooking among `PASS` candidates, guiding Best-of-3 selection toward plain, natural human prose (`PPL 12–28`) rather than over-compressed aphorisms.
3. **Automatic Reference / Bibliography Exclusion**: `split_paragraphs()` now marks entries under trailing `## References` / `## Bibliography` / `## Works Cited` headings as `is_prose=False`, eliminating false `REJECT_AI` flags on APA/MLA citation lists.
4. **Updated Rewriting Policy (`SKILL.md`)**: Step 2 and Step 4.5 explicitly ban all 6 `turnitin_*` AI-revised patterns and enforce the anti-Goodharting human sweet-spot rule.

---

## What's New in v0.3 (Cross-Detector Joint Voting & Structural Defense)

v0.2 exposed a real-world single-detector blind spot: a paragraph-by-paragraph rewrite can pass local Qwen2.5 MLX predictability while still being caught by an independent RoBERTa classifier (`mlx_only_pass`) due to surviving essay skeletons and "advanced LLM syntax" templates. v0.3 closes that gap with four coordinated upgrades:

1. **Joint MLX + RoBERTa Voting in `compare --cross-check`**: Loads `RoBERTaClassifierEngine` once per `compare` call (~0.15s on Apple Silicon MPS) and attaches `cross_check_meta` plus per-candidate `classifier_ai_prob`, `classifier_verdict`, `agreement`, and `delta_classifier_ai_prob`, prioritizing true `both_pass` candidates ahead of `mlx_only_pass`.
2. **4 RoBERTa-Sensitive `syntax_*` Tells**: `detect_lexical_tells()` now flags `syntax_opener_participle`, `syntax_with_participle`, `syntax_trailing_participle`, and `syntax_balanced_semicolon` (informational only; zero false positives on pre-2022 philosophy and CS human papers), and Step 2 bans all four in favor of plain direct SVO academic prose.
3. **Substance vs. AI Structural Filler Split (`warrants.md` + `D_fidelity`)**: `warrants.md` separates **Frozen Substance** (100% preserved) from **AI Structural Filler** (formulaic intro roadmaps, significance puffery, preachy moral wrap-ups), so `D_fidelity` never forces the author to retain ChatGPT scaffolding.
4. **Step 4.6 — Cross-Paragraph Restructuring Pass**: When full-doc `score --cross-check` finishes as `mlx_only_pass`, breaks 1-to-1 paragraph cloning by merging/splitting paragraphs and reordering argument threads across paragraphs, gated by full-document `score --cross-check` and isolated `D_fidelity`.

See [`benchmarks/v03_cross_detector_report.md`](benchmarks/v03_cross_detector_report.md) for the v0.3 cross-detector verification results (`v0 -> v0.2 -> v0.3` comparisons, human sanity check, substance fidelity audits, and side-by-side excerpts).

---

## Real-Paper Benchmark Results (v0.2 Held-Out Evaluation, N = 56)

Evaluated on **56 real online English documents** across 4 cohorts ([`benchmarks/sources_v2.md`](benchmarks/sources_v2.md)), strictly split **50% Calibration (Train, N = 28) / 50% Held-Out Test (N = 28)**: pre-2022 published papers & human essays (`14`), pre-2022 non-native ESL student essays from ELLIPSE (`14`), 6 modern AI model families (`24`: GPT-3.5-Turbo, GPT-4o, GPT-5.4-mini, Claude Sonnet 5.5, Claude Haiku 5.5, Gemini 3.8 Flash), and gibberish traps (`4`).

### Held-Out Test Split Accuracy (`N = 28`, Zero Calibration Leakage)

| Cohort (Held-Out Test) | MLX Doc Flagged | RoBERTa Doc Flagged | **MLX ∩ RoBERTa Ensemble** | Gibberish Gate |
| :--- | :---: | :---: | :---: | :---: |
| **Pre-2022 ESL Student Essays** (`N = 7`) | **0 / 7 (0.0%)** | **0 / 7 (0.0%)** | **0 / 7 (0.0%)** | 0 / 7 |
| **Pre-2022 Native Academic** (`N = 7`) | 2 / 7 (28.6%) | 3 / 7 (42.9%) | **1 / 7 (14.3%)** | 0 / 7 |
| **All Human Combined** (`N = 14`) | 2 / 14 (14.3%) | 3 / 14 (21.4%) | **1 / 14 (7.1%)** | 0 / 14 |
| **Multi-Family AI Essays** (`N = 10`) | **10 / 10 (100%)** | **10 / 10 (100%)** | **10 / 10 (100%)** | 0 / 10 |
| **Gibberish Traps** (`N = 2`) | 0 / 2 | 2 / 2 | 0 / 2 | **2 / 2 (100%)** |

### Live Multi-Round Cooling & Cross-Detector Transfer (`v0 → v0.2 → v0.3`, 3 Real Online AI Papers)

| Real AI Paper (Model) | Baseline (`v0`) | v0.2 (MLX-Only) | **v0.3 (Joint MLX + RoBERTa + Step 4.6)** | Fidelity |
| :--- | :--- | :--- | :--- | :--- |
| **CS/ML (*GAN-Enhanced Diffusion*, GPT-4o, 6 cites)** | `REJECT_AI` (Risk `88.5`, RoB `0.9999`) | **`both_pass`** (MLX `18.0`, PPL `16.72`, RoB **`0.0237`**) | **`both_pass`** (already cleared in v0.2) | **18/18 warrants & 6/6 cites** |
| **Psychology/EdTech (*FACS*, Gemini 3.8 Flash)** | `REJECT_AI` (Risk `42.6`, RoB `0.9999`) | `mlx_only_pass` (PPL `34.21` over-cooked, RoB `0.5137`) | **`both_pass`** (MLX `1.7`, calm PPL **`23.94`**, RoB **`0.0256`**, `0` tells) | **20/20 Frozen Substance** |
| **Humanities (*Bhagavad Gita*, GPT-3.5-Turbo)** | `REJECT_AI` (Risk `82.6`, RoB `0.9999`) | `mlx_only_pass` (PPL `20.55`, RoB `0.9999`, `7 syntax_*`) | **`both_pass`** (MLX `6.8`, PPL **`21.73`**, RoB **`0.0150`**, `0` tells) | **15/15 Frozen Substance** |

Full methodology, tables, and side-by-side excerpts:
- [`benchmarks/pangram_calibration_report.md`](benchmarks/pangram_calibration_report.md) (v0.6.0 offline Pangram signal mining, amber-zone recall, & cross-section boundary report)
- [`benchmarks/v05_turnitin_gap_analysis.md`](benchmarks/v05_turnitin_gap_analysis.md) (v0.5.0 empirical gap analysis with R4 baseline erratum)
- [`benchmarks/v03_cross_detector_report.md`](benchmarks/v03_cross_detector_report.md) (v0.3 joint MLX + RoBERTa `both_pass` verification & side-by-side excerpts)
- [`benchmarks/large_benchmark_report.md`](benchmarks/large_benchmark_report.md) (v0.2 N = 56 Train/Test + ESL + RoBERTa cross-check)
- [`benchmarks/detector_benchmark.md`](benchmarks/detector_benchmark.md)
- [`benchmarks/multi_round_report.md`](benchmarks/multi_round_report.md)
- [`benchmarks/hardening_report.md`](benchmarks/hardening_report.md)

---

## Repository Structure

```text
gan-humanizer/
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── install.sh
├── skills/
│   └── gan-humanizer/
│       ├── SKILL.md                      # v0.6.0 Agent Skill workflow (Pangram-calibrated + Cost-Aware Probing)
│       └── scripts/
│           └── ai_detector.py            # Offline MLX Binoculars + Fast-DetectGPT + Axis 2 + Ensemble + Cached Pangram CLI
├── tests/
│   └── test_ai_detector.py               # Automated pytest unit + live MLX/RoBERTa integration suite
└── benchmarks/
    ├── eval_pangram_offline.py           # Reproducible 100% offline Pangram calibration & separation evaluator
    ├── pangram_offline_fixtures.json     # CI-safe synthetic/anonymized prose & boundary fixtures
    ├── pangram_calibration_report.md     # v0.6.0 offline Pangram signal mining & calibration report
    ├── v05_turnitin_gap_analysis.md      # v0.5.0 empirical gap analysis (+ R4 erratum)
    ├── v03_cross_detector_report.md      # v0.3 cross-detector both_pass report & side-by-side excerpts
    ├── eval_corpus.py                    # Reproducible N=56 multi-cohort train/test evaluator
    ├── sources_v2.md                     # Provenance for all 56 real online docs (pre-2022 + ESL + 6 LLMs)
    ├── large_benchmark_report.md         # v0.2 held-out evaluation + cross-detector transfer analysis
    ├── sources.md                        # Provenance for the initial 6-paper benchmark
    ├── detector_benchmark.md             # v0.1 before/after calibration evaluation
    ├── multi_round_report.md             # Multi-round cooling on GPT-4o & GPT-3.5 real papers
    └── hardening_report.md               # Regression checks + live Gemini 4 run on Gemini 3.8 Flash paper
```

---

## Disclaimer

The local MLX detector (`Qwen2.5-1.5B` / `3B`) is an offline statistical predictability proxy modeled on published Binoculars, Perplexity, GLTR, and sliding-window principles. It does not guarantee any specific score on proprietary third-party detectors (such as Turnitin, Pangram, or GPTZero). Always review generated edits carefully to verify accuracy, citations, and compliance with your institution's academic integrity policies.

## License

[MIT](LICENSE)
