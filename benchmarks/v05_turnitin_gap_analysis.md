# `gan-humanizer` v0.5.0 Empirical Gap Analysis & Cross-Validation Summary

> **Erratum (v0.6.0 / R4 Baseline Integrity Notice):** The two anonymized student essays referenced below as `h1` and `h2` were subsequently confirmed to be AI-written and are **retracted as human baselines**. Both `h1` and `h2` are permanently excluded from all `v0.6.0+` calibration data, threshold tuning, and human baseline benchmarks. The historical `v0.5.0` tables below are preserved strictly for archival reproducibility.

This report summarizes the empirical error analysis and strictly local cross-validation behind `gan-humanizer` **v0.5.0**. All private source texts are omitted; only aggregate statistics on an **anonymized citation-heavy analytic philosophy corpus** (two revised drafts flagged by Turnitin at **64%** and **55%** AI, one untested draft, and two **anonymized student human baseline essays**) plus reachable public cohorts from `eval_corpus.py` are reported.

---

## 1. Why `v0.4.0` Missed 64% and 55% Proprietary Flags

1. **Goodharted Perplexity & Inverted Classifiers (`Qwen2.5-3B` Sentence Diagnostics)**:
   - Across `N = 79` Turnitin-flagged sentences vs. `N = 51` Turnitin-passed sentences and `N = 63` human baseline sentences:
     - Mean `ppl`: **`45.22`** (flagged) vs. `26.67` (passed) vs. `38.63` (human)
     - Mean `binoculars_score`: **`1.0900`** (flagged) vs. `1.0109` (passed) vs. `1.0840` (human)
     - Mean analytical `fast_detect_z`: **`-0.6512`** (flagged) vs. `-0.0445` (passed) vs. `-0.4546` (human)
     - Mean rare-token rate (`rank >= 1000`): **`3.78%`** (flagged) vs. `3.55%` (passed) vs. **`0.84%`** (human — `4.5x` lower)
   - Aggressive LLM compression pushed token-level perplexity upward and fooled both `v0.4.0` MLX Binoculars (`PASS`, `10.76–19.44` risk, `0` flagged paragraphs) and open-source sequence classifiers (`fakespot-ai/roberta`: `0.0941–0.2764`; `desklib/deberta-v3-large`: `0.1412–0.2236`), while those same classifiers inverted on the anonymized human baseline essays (`fakespot`: `0.6609–0.7290`; `desklib`: `0.5175–0.8492`; ensemble on combined human baseline: `0.7701`, triggering `sample_fpr_warning = True`).

2. **The Author-Prose Stylometric & Discourse Gap (Stripping Quotes & Citation Parentheticals)**:
   - Comparing the two flagged drafts (`v_flag_1`, `v_flag_2`) against the two anonymized human baseline essays (`h1`, `h2`):
     - `func_ratio`: **`0.316–0.330`** (flagged) vs. **`0.519–0.525`** (human)
     - `aux_ratio`: **`0.028`** (flagged) vs. **`0.082–0.092`** (human)
     - `mean_word_len`: **`5.93–6.16`** (flagged) vs. **`5.09–5.18`** (human)
     - `consec_long_ratio`: **`0.235–0.253`** (flagged) vs. **`0.124–0.126`** (human)
     - `hyphen_per_sent`: **`0.585–0.820`** (flagged) vs. **`0.000–0.030`** (human)
     - `pron_opener_rate`: **`0.049–0.061`** (flagged) vs. **`0.091–0.344`** (human)

---

## 2. Document-Level Scoring (`v0.4.0` vs. `v0.5.0`)

| Document | External Label | `v0.4.0` (1.5B Default) | `v0.5.0` (1.5B Default) `ai_risk` [`pred` / `ai_rev`] | `v0.5.0` (`--sample` `h1+h2`) |
| :--- | :---: | :--- | :--- | :--- |
| Flagged Draft A | 64% AI | `PASS` (`10.76`, `0` hot) | **`REJECT_AI`** (`80.16` [`10.76` / `80.16`], 6 hot) | **`REJECT_AI`** (`97.45`, 9 hot) |
| Flagged Draft B | 55% AI | `PASS` (`19.44`, `0` hot) | **`REJECT_AI`** (`62.20` [`19.44` / `62.20`], 3 hot) | **`REJECT_AI`** (`83.52`, 7 hot) |
| Untested Draft C | untested | `PASS` (`17.52`, `0` hot) | **`REJECT_AI`** (`53.57` [`17.52` / `53.57`], `3` hot paras) | **`REJECT_AI`** (`76.00`, 5 hot) |
| Human Baseline `h1` | Human | `PASS` (`20.70`, `0` hot) | **`PASS`** (`20.70` [`20.70` / `2.19`], `0` hot) | **`PASS`** (`20.70`, `0` hot) |
| Human Baseline `h2` | Human | `PASS` (`1.12`, `0` hot) | **`PASS`** (`6.33` [`1.12` / `6.33`], `0` hot) | **`PASS`** (`12.07`, `0` hot) |
| Combined `h1 + h2` | Human | `PASS` (`4.55`, `0` hot) | **`PASS`** (`4.55` [`4.55` / `2.19`], `0` hot) | **`PASS`** (`4.55`, `0` hot) |

---

## 3. Leak-Free Held-Out Cross-Validation (`v0.4.0` vs. `v0.5.0`)

### 3.1 Essay-Level Held-Out CV (`Draft A + h1 -> Draft B + h2` & Reverse)

| Granularity | Detector Version & Mode | Pooled OOF AUC | Precision | Recall | FNR | FPR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Paragraph Maj vs. Human | `v0.4.0` (Default Native Gate) | `0.2444` | `0.000` | `0.000` | `1.000` | `0.000` |
| Paragraph Maj vs. Human | `v0.5.0` (Default Native Gate) | **`0.9889`** | **`1.000`** | **`0.667`** | **`0.333`** | **`0.000`** |
| Paragraph Maj vs. Human | `v0.5.0` (`--sample` Native Gate) | **`1.0000`** | **`1.000`** | **`0.833`** | **`0.167`** | **`0.000`** |
| Paragraph Maj vs. Human | `v0.5.0` (Train-Fit L2 Logistic) | **`1.0000`** | `0.857` | **`1.000`** | **`0.000`** | `0.133` |
| 5-Sent Window (`stride=2`, `HIGH` vs `HUM`) | `v0.4.0` (Default Native Gate) | `0.2799` | `0.000` | `0.000` | `1.000` | `0.032` |
| 5-Sent Window (`stride=2`, `HIGH` vs `HUM`) | `v0.5.0` (Default Native Gate) | **`0.9892`** | **`0.957`** | **`0.595`** | **`0.405`** | **`0.033`** |
| 5-Sent Window (`stride=2`, `HIGH` vs `HUM`) | `v0.5.0` (`--sample` Native Gate) | **`0.9964`** | **`0.971`** | **`0.892`** | **`0.108`** | **`0.033`** |
| 5-Sent Window (`stride=1`, `HIGH` vs `HUM`) | `v0.4.0` (Default Native Gate) | `0.3048` | `0.000` | `0.000` | `1.000` | `0.017` |
| 5-Sent Window (`stride=1`, `HIGH` vs `HUM`) | `v0.5.0` (`--sample` Native Gate) | **`0.9977`** | **`0.984`** | **`0.840`** | **`0.160`** | **`0.018`** |

### 3.2 5-Fold Paragraph-Slot `GroupKFold` CV (`P2..P15`)

| Granularity | Detector Version & Mode | Pooled OOF AUC | Precision | Recall | FNR | FPR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Paragraph Maj vs. Human | `v0.4.0` (Default Native Gate) | `0.2444` | `0.000` | `0.000` | `1.000` | `0.000` |
| Paragraph Maj vs. Human | `v0.5.0` (Default Native Gate) | **`0.9889`** | **`1.000`** | **`0.667`** | **`0.333`** | **`0.000`** |
| Paragraph Maj vs. Human | `v0.5.0` (`--sample` Native Gate) | **`0.9889`** | **`1.000`** | **`0.833`** | **`0.167`** | **`0.000`** |
| 5-Sent Window (`stride=2`, `HIGH` vs `HUM`) | `v0.4.0` (Default Native Gate) | `0.3265` | `0.000` | `0.000` | `1.000` | `0.000` |
| 5-Sent Window (`stride=2`, `HIGH` vs `HUM`) | `v0.5.0` (Default Native Gate) | **`0.9898`** | **`1.000`** | **`0.679`** | **`0.321`** | **`0.000`** |
| 5-Sent Window (`stride=2`, `HIGH` vs `HUM`) | `v0.5.0` (`--sample` Native Gate) | **`1.0000`** | **`1.000`** | **`0.929`** | **`0.071`** | **`0.000`** |

---

## 4. Public Cohort Regression Check (`eval_corpus.py`, Reachable Cohorts)

- `ai_multi_gpt35` (`N = 4`): **`4/4` (`100%`)** recall (`REJECT_AI`) in both `v0.4.0` and `v0.5.0`.
- `gibberish` (`N = 4`): `3/4` `REJECT_GIBBERISH` + `1/4` `REJECT_AI` = **`4/4` (`100%`)** rejected in `v0.5.0` (vs. `3/4` in `v0.4.0`).
- `human_esl` (`N = 14`): **`0/14` (`0.0%`)** document-level FPR in both `v0.4.0` and `v0.5.0` (para-level gate `5/14` unchanged).
- `human_academic` (`N = 11` reachable Ghostbuster essays): `v0.4.0` doc `3/11` / para gate `6/11`; `v0.5.0` doc `4/11` / para gate `7/11`. *(Note: upstream `dropslop/ai-tells-student-essays` HF datasets-server endpoint returned HTTP 404 at evaluation time.)*
