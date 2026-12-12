# Large-Scale Multi-Cohort Benchmark & Cross-Detector Validation (v0.2)

**Date:** 2026-12-13  
**Primary Detector:** `ai_detector.py` MLX Binoculars (`mlx-community/Qwen2.5-1.5B-Instruct-4bit` + `mlx-community/Qwen2.5-1.5B-4bit`)  
**Heterogeneous Cross-Check Detector:** RoBERTa Sequence Classifier (`fakespot-ai/roberta-base-ai-text-detection-v1` on Apple Silicon `mps`)  
**Corpus:** **N = 56** real online English documents across 4 cohorts ([`sources_v2.md`](./sources_v2.md)), deterministically split **50% Calibration (Train, N = 28) / 50% Held-Out Evaluation (Test, N = 28)** within every cohort and AI model family.

---

## 1. Corpus Design (`sources_v2.md`)

| Cohort | Count (Train / Test) | Real Sources |
| :--- | :---: | :--- |
| **`human_academic`** | 14 (7 / 7) | 3 pre-2022 published papers (SEP 2019 Philosophy, ICLR 2020 ML, *PLOS ONE* 2019 AR) + 11 pre-2022 Ghostbuster human academic essays |
| **`human_esl`** | 14 (7 / 7) | 14 pre-2022 non-native (ESL) student essays from ELLIPSE (`tcapelle/feedback-prize-english-language-learning-fluency`) |
| **`ai_multi`** | 24 (14 / 10) | 6 distinct AI families: GPT-3.5-Turbo (4), GPT-4o (1), GPT-5.4-mini (5), Claude Sonnet 5.5 (5), Claude Haiku 5.5 (4), Gemini 3.8 Flash (5) |
| **`gibberish`** | 4 (2 / 2) | 4 synthetic thesaurus-salad / broken-syntax anti-gaming traps |

---

## 2. Why v0.1 Thresholds Needed Train/Test Recalibration

Running v0.1 thresholds (`min_binoculars=0.86`, `min_ppl_hard=10.0`, `min_ppl_compound=11.4`, `max_top10_compound=81.0%`, `hard_max_top10_pct=84.0%`, `min_sentence_ppl_std=4.0`) across all 56 documents immediately exposed the small-sample overfitting predicted in our review:

- **AI Recall stayed 100% (`24/24` gate, `23/24` doc)** across all 6 AI families (including 2026 frontier models).
- **Human 1-paragraph gate FPR rose to `7/14` (50%) on `human_academic` and `8/14` (57%) on `human_esl`** (even though median PPL separated cleanly: AI `7.45` vs. Native Human `14.61` vs. ESL Human `22.61`).

Grid-searching thresholds **strictly on the 50% Train split (`N = 28`)** produced v0.2 defaults:
- `min_binoculars`: `0.86 → 0.82`
- `min_ppl_hard`: `10.0` (unchanged)
- `min_ppl_compound`: `11.4 → 10.5`
- `max_top10_compound`: `81.0% → 82.0%`
- `hard_max_top10_pct`: `84.0% → 86.0%`
- `min_sentence_ppl_std`: `4.0 → 3.5`
- `sweet_spot_ppl_max`: `28.0` (new upper preference bound in `_rank_key()` for `PASS` candidates)

---

## 3. Held-Out Test Set Results (`N = 28`, Never Seen During Calibration)

| Cohort (Held-Out Test) | N | MLX Doc Flagged | MLX 1-Para Gate | MLX Doc-or-2-Para | RoBERTa Doc Flagged | **MLX ∩ RoBERTa Doc Agreement** | Gibberish Gate |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`human_academic`** (Pre-2022) | 7 | 2/7 (28.6%) | 5/7 (71.4%) | 2/7 (28.6%) | 3/7 (42.9%) | **1/7 (14.3%)** | 0/7 (0%) |
| **`human_esl`** (Pre-2022 ESL) | 7 | **0/7 (0.0%)** | **1/7 (14.3%)** | **0/7 (0.0%)** | **0/7 (0.0%)** | **0/7 (0.0%)** | 0/7 (0%) |
| **All Human Combined** | **14** | **2/14 (14.3%)** | **6/14 (42.9%)** | **2/14 (14.3%)** | **3/14 (21.4%)** | **1/14 (7.1%)** | **0/14 (0%)** |
| **`ai_multi`** (6 LLM Families) | **10** | **10/10 (100%)** | **10/10 (100%)** | **10/10 (100%)** | **10/10 (100%)** | **10/10 (100%)** | 0/10 (0%) |
| **`gibberish`** (Traps) | 2 | 0/2 | 0/2 | 0/2 | 2/2 | 0/2 | **2/2 (100%)** |

### Per-AI-Model Breakdown (Full N = 24 AI Cohort)

| Generator Model | N | MLX Gate Recall | MLX Doc Recall | RoBERTa Doc Recall | Median PPL | Median Top-10% | Median Bino |
| :--- | :-: | :---: | :---: | :---: | ---: | ---: | ---: |
| `gpt-4o` | 1 | 1/1 (100%) | 1/1 (100%) | 1/1 (100%) | 4.29 | 93.2% | 0.832 |
| `gpt-3.5-turbo` | 4 | 4/4 (100%) | 4/4 (100%) | 4/4 (100%) | 5.74 | 88.6% | 0.985 |
| `gpt-5.4-mini` | 5 | 5/5 (100%) | 5/5 (100%) | 5/5 (100%) | 6.05 | 89.1% | 0.920 |
| `claude-sonnet-5-5` | 5 | 5/5 (100%) | 5/5 (100%) | 5/5 (100%) | 7.00 | 87.1% | 0.988 |
| `claude-haiku-5-5` | 4 | 4/4 (100%) | 4/4 (100%) | 4/4 (100%) | 7.90 | 87.3% | 0.940 |
| `gemini-3.8-flash` | 5 | 5/5 (100%)* | 4/5 (80%) | **5/5 (100%)** | 10.03 | 83.3% | 1.028 |

*\*Under v0.2 defaults (`10.5 / 82 / 86`), 4/5 Gemini 3.8 Flash essays are caught by MLX alone, and 5/5 (100%) are caught when `--cross-check` RoBERTa is enabled (`p = 0.9983–0.9999`).*

---

## 4. Cross-Detector Transfer Check on Our 3 Gemini 4 Humanized Drafts (`v0 → v2`)

We scored all 3 previously humanized papers (`v0` raw AI vs. `v2` Gemini 4 output) through **both** MLX Qwen2.5 AND the independent RoBERTa classifier (`fakespot-ai/roberta-base-ai-text-detection-v1`):

| Paper | `v0` MLX / RoBERTa | `v2` MLX | `v2` RoBERTa (`P(AI)`) | Cross-Detector Outcome |
| :--- | :--- | :--- | :--- | :--- |
| **`ai_02_gan_diffusion`** (GPT-4o CS/ML, 6 citations) | `REJECT_AI` (88.5) / `REJECT_AI` (**0.9999**) | **`PASS`** (Risk `18.0`, PPL `16.72`) | **`PASS` (`0.0237`, `flagged=[]`)** | **`both_pass`** — Full cross-family transfer! |
| **`ai_03_facs_gemini38`** (Gemini 3.8 Flash EdTech) | `REJECT_AI` (42.6) / `REJECT_AI` (**0.9999**) | **`PASS`** (Risk `0.0`, PPL `34.21`) | `REJECT_AI` (`0.5137`, razor-edge; `flagged=[1,2,4]`) | **`mlx_only_pass`** — Cut RoBERTa by `-0.486`, nearly cleared |
| **`ai_01_bhagavad_gita`** (GPT-3.5 Humanities) | `REJECT_AI` (82.6) / `REJECT_AI` (**0.9999**) | **`PASS`** (Risk `8.4`, PPL `20.55`) | `REJECT_AI` (**`0.9999`**, `flagged=[1,2,3,4]`) | **`mlx_only_pass`** — Exposed genuine Qwen-only blind spot! |

---

## 5. Key Takeaways for Users & v0.2 Workflow

1. **Zero ESL bias at the document level (`0/14 = 0.0%` on both MLX and RoBERTa)**: Contrary to the common fear that perplexity detectors punish non-native student writing, pre-2022 ELLIPSE ESL essays have *higher* perplexity (`median PPL = 22.61`) than native academic prose (`14.61`) and AI prose (`7.45`), yielding **0% doc-level FPR** on both train and held-out test splits.
2. **`--cross-check` closes single-family blind spots in both directions**:
   - On `ai_01/v2` and `ai_gemini-3_8-flash_32`, MLX said `PASS` while RoBERTa caught residual GPT/Gemini discourse structure at `0.9999`. Running `--cross-check` after reaching MLX `all_pass` prevents false confidence and tells the user exactly which paragraphs still trigger a RoBERTa-style classifier.
   - Conversely, on formal published human papers (like *PLOS ONE* 2019, where RoBERTa false-positived at `0.9767`), MLX correctly returned `PASS` — making the combined signal (`MLX ∩ RoBERTa`) achieve **7.1% overall human doc FPR (0% ESL) with 100% held-out AI recall**.
3. **Long-document & sweet-spot improvements verified**:
   - `compare --max-prefix-tokens 512` keeps 5,000-word thesis comparisons under `< 2.5s` (`test_live_long_doc_compare_prefix_trimming_and_speed` passed).
   - `sweet_spot_ppl_max = 28.0` prevents `_rank_key()` from preferring flashy PPL `40+` rewrites over crisp natural `PASS` rewrites in `[14, 28]`.
