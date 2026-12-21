# `gan-humanizer` v0.6.0 Offline Pangram Calibration & Signal Mining Report

This report summarizes the **100% offline** signal-mining and calibration study (`0` live API calls) behind `gan-humanizer` **v0.6.0**. All private source texts and raw API payloads are excluded; only anonymized aggregate statistics across two saved Pangram v4.1 iterative runs and our CI-safe synthetic fixture suite (`benchmarks/eval_pangram_offline.py`) are reported.

---

## 1. Datasets Analyzed (Offline, Anonymized)

1. **Dataset A (20-round iterative run)**:
   - `21` unique full-document Pangram-scored rounds (`r1` at `86.30%` AI / `9.62%` Human through `r21` at `12.43%` AI / `87.57%` Human and `r22` at `14.50%` AI / `75.00%` Human across `70` windows).
   - `N = 137` clearly separated prose paragraphs (overlap-weighted Pangram AI share `>= 0.70` flagged [`88`] vs. `<= 0.10` cleared [`49`]).
2. **Dataset B (multi-section rewrite run)**:
   - `45` unique full-document Pangram-scored drafts plus `25` isolated short-section zero-AI probes (`< 450` words, `< 5%` AI) and `17` stitched multi-section flagged drafts (`450–799` words, `>= 40%` AI).
   - `N = 346` clearly separated prose paragraphs (`324` flagged vs. `22` cleared).
3. **Combined Saved Corpus (`N = 483` paragraphs: `412` flagged vs. `71` cleared)** and **Synthetic Fixtures (`N = 12` paragraphs + `2` cross-section boundary pairs)** evaluated reproducibly via `benchmarks/eval_pangram_offline.py`.

---

## 2. Why `v0.5.0` Under-Recalled Pangram Flags (The `38–61` Amber Zone)

Across the combined saved corpus (`N = 483`), `v0.5.0`'s hard Axis 2 cutoff (`max_ai_revised_risk = 62.0`) achieved **`1.0000` precision (`0.0000` FPR)**, but only **`0.0971` (`9.7%`) recall** (`0.2841` on Dataset A; `0.0463` on Dataset B):
- `78` Pangram-flagged paragraphs sat in the **`38.0–61.9` amber zone** (`16` in Dataset A, `62` in Dataset B), passing `v0.5.0` locally (`0 / 78` caught) while still being flagged at `>= 70%` AI share by Pangram.
- Even at the whole-document level in Dataset A, `r1` (`86.30%` AI) scored `ai_revised_risk = 60.29` under `v0.5.0` — just below the `62.0` cutoff — whereas `v0.6.0 --calibration-profile pangram` raises it to `64.35` (flagged cleanly).
- Meanwhile, higher local token perplexity (`ppl`) on Dataset A did not imply human prose: `r1` (`86.30%` AI) had `ppl = 18.19` with compressed syntax (`long_sent_ratio = 0.57`, `short4_ratio = 0.404`, `nom_ratio = 0.058`), whereas `r22` (`14.50%` AI / `75.00%` Human) settled at calm natural `ppl = 15.09` with `short4_ratio = 0.469`, `nom_ratio = 0.043`, `first_person_rate = 0.0192`, `commas_per_sent = 1.22`, and `long_sent_ratio = 0.30`.

---

## 3. Author-Prose Feature Separation (Quotes & Citations Stripped)

Evaluating the 5 new v0.6.0 stylometric signals alongside existing Axis 2 features across the combined corpus (`N = 483`) and individual datasets:

| Stylometric Feature | Dataset A Flagged vs. Cleared (`\|AUC\|`) | Dataset B Flagged vs. Cleared (`\|AUC\|`) | Combined Flagged vs. Cleared (`\|AUC\|`) | v0.6.0 Target Guidance |
| :--- | :---: | :---: | :---: | :--- |
| **`commas_per_sent`** | `1.2627` vs `1.2313` (`0.5359`) | `0.9146` vs `1.5364` (**`0.8436`**) | `0.9890` vs `1.3258` (**`0.7425`**) | `>= 1.20` natural clause cadence |
| **`consec_long_ratio`** | `0.2157` vs `0.1647` (**`0.7812`**) | `0.1892` vs `0.1303` (**`0.7761`**) | `0.1949` vs `0.1540` (**`0.7213`**) | Keep low via short connectors |
| **`mean_word_len`** | `5.7422` vs `5.2360` (**`0.8257`**) | `5.4103` vs `5.1407` (**`0.7288`**) | `5.4812` vs `5.2065` (**`0.7104`**) | Plain Anglo-Saxon vocabulary |
| **`long_sent_ratio`** | `0.3517` vs `0.3639` (`0.5404`) | `0.2019` vs `0.3403` (`0.6860`) | `0.2339` vs `0.3566` (`0.6840`) | `<= 0.30` (Dataset A `0.57 -> 0.30`) |
| **`short4_ratio`** | `0.4364` vs `0.4832` (**`0.7796`**) | `0.4641` vs `0.5194` (**`0.7291`**) | `0.4581` vs `0.4944` (**`0.6828`**) | `>= 0.46` (`<= 4`-char author words) |
| **`func_ratio`** | `0.3829` vs `0.4290` (**`0.7856`**) | `0.4068` vs `0.4209` (`0.6113`) | `0.4017` vs `0.4265` (`0.6767`) | Restore finite clauses & auxiliaries |
| **`first_person_rate`** | `0.0117` vs `0.0215` (**`0.7208`**) | `0.0144` vs `0.0260` (**`0.7083`**) | `0.0138` vs `0.0229` (**`0.6749`**) | Natural `I/we/my/our` where genre fits |
| **`hyphen_per_sent`** | `0.9004` vs `0.3850` (**`0.7749`**) | `0.4083` vs `0.2159` (`0.6526`) | `0.5134` vs `0.3326` (`0.6140`) | Avoid coined hyphen compression |
| **`nom_ratio`** | `0.0570` vs `0.0389` (**`0.7115`**) | `0.0446` vs `0.0398` (`0.5323`) | `0.0473` vs `0.0392` (`0.6047`) | `<= 0.05` (unpack `-tion/-ment/-ity`) |

---

## 4. Before / After Separation & Amber-Zone Recall (`v0.5.0` vs. `v0.6.0`)

Reproduced directly via `benchmarks/eval_pangram_offline.py` (`0` live API calls):

### 4.1 Saved Pangram Datasets (Anonymized)

| Cohort | Model / Profile | Threshold | ROC-AUC | Precision | Recall | FPR | F1 | Amber Zone (`38–61`) Caught |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dataset A** (`N=137`) | `v0.5.0` baseline | `62.0` | `0.8241` | `1.0000` | `0.2841` | `0.0000` | `0.4425` | `0 / 16` (`0.0%`) |
| **Dataset A** (`N=137`) | `v0.6.0 default` | `62.0` | `0.8286` | `1.0000` | `0.2841` | `0.0000` | `0.4425` | `2 / 16` (`amber_warning`: **`16/16`**) |
| **Dataset A** (`N=137`) | **`v0.6.0 pangram`** | `44.0` | **`0.8501`** | `0.9434` | **`0.5682`** | `0.0612` | **`0.7092`** | **`16 / 16` (`100.0%`)** |
| **Dataset A** (`N=137`) | `v0.6.0 pangram_align` | `40.0` | **`0.8593`** | `0.9219` | **`0.6705`** | `0.1020` | **`0.7764`** | — |
| **Dataset B** (`N=346`) | `v0.5.0` baseline | `62.0` | `0.4767` | `1.0000` | `0.0463` | `0.0000` | `0.0885` | `0 / 62` (`0.0%`) |
| **Dataset B** (`N=346`) | `v0.6.0 default` | `62.0` | `0.6292` | `1.0000` | `0.0617` | `0.0000` | `0.1162` | `5 / 62` (`amber_warning`: **`56/62`**) |
| **Dataset B** (`N=346`) | **`v0.6.0 pangram`** | `44.0` | **`0.6860`** | **`1.0000`** | **`0.3056`** | **`0.0000`** | **`0.4681`** | **`59 / 62` (`95.2%`)** |
| **Dataset B** (`N=346`) | `v0.6.0 pangram_align` | `40.0` | **`0.7862`** | `0.9863` | **`0.4444`** | `0.0909` | **`0.6127`** | — |
| **Combined** (`N=483`) | `v0.5.0` baseline | `62.0` | `0.6245` | `1.0000` | `0.0971` | `0.0000` | `0.1770` | `0 / 78` (`0.0%`) |
| **Combined** (`N=483`) | `v0.6.0 default` | `62.0` | `0.6933` | `1.0000` | `0.1092` | `0.0000` | `0.1969` | `7 / 78` (`amber_warning`: **`72/78`**) |
| **Combined** (`N=483`) | **`v0.6.0 pangram`** | `44.0` | **`0.7161`** | `0.9803` | **`0.3617`** | `0.0423` | **`0.5284`** | **`75 / 78` (`96.2%`)** |
| **Combined** (`N=483`) | `v0.6.0 pangram_align` | `40.0` | **`0.7621`** | `0.9667` | **`0.4927`** | `0.0986` | **`0.6527`** | — |

Key takeaways:
- Preserving `max_ai_revised_risk = 62.0` in `--calibration-profile default` leaves `0.0000` FPR intact while adding `amber_warning` (`>= 42.0`), which surfaces **`72 / 78` (`92.3%`)** of amber-zone flagged paragraphs without breaking existing `default` thresholds.
- Enabling `--calibration-profile pangram` raises combined recall **3.72×** (`0.0971 -> 0.3617`, F1 `0.1770 -> 0.5284`) and catches **`75 / 78` (`96.2%`)** of amber-zone paragraphs while keeping FPR at `0.0423` (`0.0000` on Dataset B).

### 4.2 CI-Safe Synthetic Fixtures (`benchmarks/pangram_offline_fixtures.json`, `N=12`)

| Model / Profile | Threshold | ROC-AUC | Precision | Recall | FPR | F1 | Amber Zone (`N=4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0.5.0` baseline | `62.0` | `1.0000` | `1.0000` | `0.3333` | `0.0000` | `0.5000` | `0 / 4` |
| `v0.6.0 default` | `62.0` | `1.0000` | `1.0000` | `0.8333` | `0.0000` | `0.9091` | `3 / 4` (`amber_warning`: `4/4`) |
| **`v0.6.0 pangram`** | `44.0` | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`0.0000`** | **`1.0000`** | **`4 / 4`** |

---

## 5. Cross-Section Boundary Blind Spot Evidence

Offline inspection of **Dataset B** exposed an important sliding-window boundary effect:
- `25` isolated short-section probes (`< 450` words) scored `< 5%` AI individually (including `0.0000` AI / `88.7%–100%` Human on isolated intro, body, and conclusion sections).
- When adjacent individually-cleared sections were stitched together (`17` multi-section drafts, `450–799` words), Pangram AI jumped to `0.5898–0.9421` across the stitched boundaries; in full-document scoring (`1,545` words), `45.40%` of the document was flagged, with **`451 / 724` (`62.29%`)** cross-paragraph/cross-section boundary windows flagged across Dataset B full drafts (`128 / 342` or `37.43%` in Dataset A).
- In the synthetic cross-section fixture test, `boundary_uniform_ai` scored `60.68` under `v0.5.0` (missed at `62.0`) vs. `77.23` under `v0.6.0 pangram` (caught), while `boundary_varied_human` stayed cleanly at `17.72`.

**Workflow implications for v0.6.0**:
1. Target **`ai_revised_risk < 35.0`** (never stop in the `38–61` amber zone) and vary clause cadence, sentence length, and nominalization density across section transitions (`SKILL.md` Step 2 & Step 4.5).
2. Use `--pangram-probe` (with `--pangram-scope auto|paragraph|window`, SHA-256 caching, and `--pangram-budget 5`) only as an optional targeted check on locally flagged hot spots/windows, and reserve full-document `--pangram` strictly for **final verification**.
