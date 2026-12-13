# `gan-humanizer` v0.3 Cross-Detector Verification Report

**Date:** 2026-12-13  
**Rewriter Model:** Gemini 4  
**Primary Detector (`--preset fast`):** `mlx-community/Qwen2.5-1.5B-Instruct-4bit` (performer) + `mlx-community/Qwen2.5-1.5B-4bit` (observer)  
**Cross-Check Classifier (`--cross-check`):** `fakespot-ai/roberta-base-ai-text-detection-v1` (threshold `0.50`, Apple Silicon MPS)

---

## Executive Summary

v0.3 resolves the single-family blind spot exposed in v0.2—where humanizations passed local MLX Qwen2.5 predictability gates (`mlx_only_pass`) while an independent RoBERTa classifier still flagged either residual advanced LLM syntax + 4-paragraph essay structure (`ai_01`, RoBERTa `0.9999`) or borderline/over-cooked prose (`ai_03`, RoBERTa `0.5137`, PPL `34.21`).

Under the upgraded v0.3 workflow (**Frozen Substance vs. AI Structural Filler split**, **4 banned `syntax_*` tells**, **joint `compare --cross-check` voting**, and **Step 4.6 Cross-Paragraph Restructuring**), **both** real online AI essays now achieve clean **`both_pass`** across both default and `--sample`-calibrated modes—passing MLX Qwen2.5 **and** passing RoBERTa on **every single paragraph as well as the full document**, with **`0` lexical/syntax tells**, **calmer natural academic perplexity**, and **100% Frozen Substance fidelity**:

- **`ai_01` (GPT-3.5 *Bhagavad Gita*)**: RoBERTa `P(AI)` dropped from **`0.9999` (`v0` & `v0.2`) -> `0.0150` (`v0.3`)**, with **0/2 paragraphs flagged** (`P1 = 0.0712`, `P2 = 0.0813`), MLX `PASS` at natural academic PPL **`21.73`** (`sweet_spot_warning = False` on all paragraphs), `0` tells (down from `8` tells / `7` `syntax_*` in v0.2), and **`15/15` Frozen Substance preserved**.
- **`ai_03` (Gemini 3.8 Flash *FACS*)**: Reached **`both_pass` on Round 1** via `compare --cross-check` joint voting. RoBERTa `P(AI)` dropped from **`0.9999` (`v0`) / `0.5137` (`v0.2`) -> `0.0256` (`v0.3`)**, with **0/4 paragraphs flagged** (`P1 = 0.4569`, `P2 = 0.1763`, `P3 = 0.2307`, `P4 = 0.0466`), MLX `PASS` at **`23.94` PPL** (**`10.27` PPL calmer** than v0.2's over-cooked `34.21`), `0` tells, and **`20/20` Frozen Substance preserved**.
- **Human Paper Regression Check**: **`0/3` MLX false positives** across all three pre-2022 published human papers (`human_01_philosophy.md`, `human_02_cs_ml.md`, `human_03_social_bio.md`), and only **`1` genuine `syntax_*` hit** across 11 human paragraphs.

---

## 1. End-to-End Comparison: `v0 -> v0.2 -> v0.3`

All scores below were measured consistently with the v0.3 `ai_detector.py score --cross-check --json` pipeline (both default and `--sample`-calibrated runs produced identical `both_pass` verdicts on `v0.3`).

### Target 1: `ai_01.md` (GPT-3.5 *Bhagavad Gita*)

| Stage | MLX Verdict | MLX Risk | Mean PPL | Top-10% | Binoculars | Burstiness (std) | RoBERTa Doc `P(AI)` | RoBERTa Verdict (Flagged Paras) | Agreement | `lexical_tells` (`syntax_*`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :---: |
| **`v0` (raw GPT-3.5)** | `REJECT_AI` | 82.6 | 4.71 | 91.7% | 0.927 | 2.26 | `0.9999` | `REJECT_AI` (`[1, 2, 3, 4]`) | `both_reject` | `9` (`0`) |
| **`v0.2` (1-to-1 rewrite)** | `PASS` | 8.4 | 20.55 | 71.8% | 1.038 | 29.12 | `0.9999` | `REJECT_AI` (`[1, 2, 3, 4]`) | `mlx_only_pass` | `8` (`7`) |
| **`v0.3` R1 (`compare --cross-check`)** | `PASS` | 20.9 | 17.60 | 75.1% | 0.988 | 14.29 | `0.9996` | `REJECT_AI` (`[1, 2, 3, 4]`) | `mlx_only_pass` | `0` (`0`) |
| **`v0.3` Final (Step 4.6 restruct + P2 polish)** | **`PASS`** | **6.8** | **21.73** | **72.4%** | **1.010** | **13.86** | **`0.0150`** | **`PASS` (`[]`)** | **`both_pass`** | **`0` (`0`)** |

**`ai_01` v0.3 Per-Paragraph Breakdown (`--sample human_01_philosophy.md` & default):**
- **P1**: MLX `PASS` (`risk = 7.3`, `PPL = 21.63`, `Top-10% = 73.0%`, `bino = 1.029`, `sweet_spot_warning = False`, `tells = []`) | RoBERTa **`0.0712 (PASS)`**
- **P2**: MLX `PASS` (`risk = 6.4`, `PPL = 21.91`, `Top-10% = 71.3%`, `bino = 0.978`, `sweet_spot_warning = False`, `tells = []`) | RoBERTa **`0.0813 (PASS)`**
- **Stylometric distance vs. `human_01_philosophy.md`**: `PPL +6.59`, `Top-10% -4.56pp`, `sent_len 15.7±4.5 vs 29.0±8.0`, `TTR 0.663 vs 0.469`.

**Key Diagnostic Finding on `ai_01`:** Round 1 (`r1_full`) eliminated all 9 clichés and all 7 `syntax_*` tells (`tells = 0`), yet keeping ChatGPT's 4-paragraph theme-by-theme summary skeleton still yielded RoBERTa `0.9996` (`mlx_only_pass`). Triggering **Step 4.6**—merging the 4 short summary blocks into 2 cohesive analytical paragraphs, cutting AI Structural Filler (intro roadmap, significance puffery, preachy reader wrap-up), and replacing stacked encyclopedic clauses with plain direct SVO sentences—dropped RoBERTa from `0.9996` to **`0.0150`** while keeping natural academic PPL (`21.73`).

---

### Target 2: `ai_03.md` (Gemini 3.8 Flash *FACS in Classrooms*)

| Stage | MLX Verdict | MLX Risk | Mean PPL | Top-10% | Binoculars | Burstiness (std) | RoBERTa Doc `P(AI)` | RoBERTa Verdict (Flagged Paras) | Agreement | `lexical_tells` (`syntax_*`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :---: |
| **`v0` (raw Gemini 3.8 Flash)** | `REJECT_AI` | 42.6 | 11.26 | 81.4% | 1.043 | 11.21 | `0.9999` | `REJECT_AI` (`[1, 2, 3, 4]`) | `both_reject` | `5` (`1`) |
| **`v0.2` (MLX-only Best-of-3)** | `PASS` | 0.0 | **34.21** *(4/4 `sw`)* | 65.4% | 1.107 | 99.87 | `0.5137` | `REJECT_AI` (`[1, 2, 4]`) | `mlx_only_pass` | `2` (`2`) |
| **`v0.3` Final (R1 `compare --cross-check`)** | **`PASS`** | **1.7** | **23.94** *(1/4 `sw`)* | **69.3%** | **1.081** | **24.43** | **`0.0256`** | **`PASS` (`[]`)** | **`both_pass`** | **`0` (`0`)** |

**`ai_03` v0.3 Per-Paragraph Breakdown (`--sample human_03_social_bio.md` & default):**
- **P1**: MLX `PASS` (`risk = 0.0`, `PPL = 31.63`, `Top-10% = 62.6%`, `bino = 1.149`, `tells = []`) | RoBERTa **`0.4569 (PASS)`**
- **P2**: MLX `PASS` (`risk = 2.2`, `PPL = 24.15`, `Top-10% = 69.5%`, `bino = 1.073`, `tells = []`) | RoBERTa **`0.1763 (PASS)`**
- **P3**: MLX `PASS` (`risk = 18.4`, `PPL = 17.48`, `Top-10% = 74.0%`, `bino = 1.024`, `tells = []`) | RoBERTa **`0.2307 (PASS)`**
- **P4**: MLX `PASS` (`risk = 2.8`, `PPL = 25.94`, `Top-10% = 70.2%`, `bino = 1.083`, `tells = []`) | RoBERTa **`0.0466 (PASS)`**
- **Stylometric distance vs. `human_03_social_bio.md`**: `PPL +11.50`, `Top-10% -10.84pp`, `sent_len 18.1±6.2 vs 27.8±9.5`, `TTR 0.642 vs 0.560`.

**Why `compare --cross-check` Joint Voting Mattered on `ai_03`:** On Round 1 P3, MLX-only scoring would have selected Candidate C (`MLX risk = 5.2`, `RoBERTa = 0.9990`, `2 syntax_*` tells) or Candidate B (`MLX risk = 8.6`, `RoBERTa = 0.9313`). Joint `--cross-check` voting instead selected **Candidate A** (`MLX PASS`, `PPL = 19.54`, `RoBERTa = 0.2307`, `both_pass`)—resulting in a single-round full-document `both_pass` (`0.0256`) with **`10.27` lower, far calmer PPL** than v0.2 (`23.94` vs. `34.21`).

---

## 2. Human Paper Regression Sanity Check (Pre-2022 Published Papers)

| Human Paper | MLX Verdict | MLX Risk | Mean PPL | Top-10% | Binoculars | RoBERTa Doc `P(AI)` | RoBERTa Flagged Paras | Total `lexical_tells` | `syntax_*` Tells |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :--- |
| `human_01_philosophy.md` | **`PASS`** | 29.3 | 15.14 | 76.9% | 0.981 | `0.0407` | `[1, 2, 3]` *(short 2–4 sent paras; P4 = `0.0052`)* | `0` | `0` |
| `human_02_cs_ml.md` | **`PASS`** | 29.0 | 14.78 | 76.2% | 1.041 | `0.2022` | `[2, 3, 4]` *(P1 = `0.1638`)* | `0` | `0` |
| `human_03_social_bio.md` | **`PASS`** | 42.0 | 12.44 | 80.1% | 1.029 | `0.9767` | `[1, 3]` *(P2 = `0.2527`)* | `1` | `1` (`P3:syntax_with_participle:with dozens of people socializing`) |

- **MLX False-Positive Rate:** **`0 / 3` (0.0%)** — zero regression from v0.2.
- **New `syntax_*` Tell Precision:** Only **`1`** genuine hit across all **11** human paragraphs (a real `with dozens of people socializing` participial phrase in `human_03` P3), vs. **`7` hits** caught on `ai_01` v0.2 (`100%` of the targeted LLM fallback patterns).
- **Honest Note on RoBERTa Calibration:** Even pre-2022 published human papers show elevated per-paragraph RoBERTa probabilities on short 2-sentence paragraphs (`human_01` doc `0.0407` vs. P1 `0.8461`) and on explanatory technology prose (`human_03` doc `0.9767`). That reinforces `gan-humanizer`'s design: **MLX Qwen2.5 remains the calibrated primary hard gate (`0%` human FPR)**, while RoBERTa `--cross-check` serves as a high-sensitivity secondary cross-family verifier.

---

## 3. Substance Fidelity Audit (`D_fidelity`)

Both final drafts passed strict item-by-item `D_fidelity` verification against their frozen `warrants.md` checklists and untouched `v0.md` originals (`v03_runs/ai_01/fidelity_audit.json`, `v03_runs/ai_03/fidelity_audit.json`).

| Target | Frozen Substance Items | Preserved | Attributions Preserved | Citations / Quotes / Numbers Intact | Allowed AI Structural Filler Removed | `D_fidelity` Verdict |
| :--- | :---: | :---: | :--- | :--- | :--- | :---: |
| **`ai_01`** | 15 (`FS1`–`FS15`) | **15 / 15 (100%)** | All 5 Krishna attributions (`FS6, FS7, FS10, FS11, FS14`) intact | `Bhagavad Gita`, `700 verses`, `Hindu scripture`, `Arjuna`, `Lord Krishna`, `dharma`, `detachment`, `self-control`, `self-realization`, `divine will`, `social order` | Intro roadmap, generic significance puffery, `"delves into... highlighting"` meta-commentary, preachy reader-reflection wrap-up, mechanical `"Furthermore,"`/`"Moreover,"` openers | **`PASS` (`0` vetoes)** |
| **`ai_03`** | 20 (`FS1`–`FS20`) | **20 / 20 (100%)** | All 6 attributions (`Nick D'Alto` ×3, `Paul Ekman` ×1, `Critics` ×2) intact | `"Making Mona Lisa Smile"`, `Nick D’Alto`, `FACS`, `Paul Ekman`, `forty-three` muscles, `twenty-five to thirty` students, `"Action Units"`, `microexpressions`, `Mona Lisa` (happiness, disgust, neutral contemplation), `math module`, `furrowed brow`, `tightened lip` | `"unlocked the secrets"`, `"revolutionize"`, mechanical `"First,"`/`"Furthermore,"`/`"Conversely,"` signposts, paired `"Some critics may argue... Others might point out..."` template | **`PASS` (`0` vetoes)** |

---

## 4. Integration Check & Live Bug Fixed During Verification

1. **CLI & JSON Contract Sync (`SKILL.md` <-> `ai_detector.py`)**: Confirmed 100% alignment on `--cross-check`, `--classifier-model`, `--classifier-threshold`, top-level `cross_check_meta` (`0.176s` RoBERTa scoring for 3 candidates on MPS), per-entry `classifier_ai_prob` / `classifier_verdict` / `agreement` / `delta_classifier_ai_prob`, and all 4 `syntax_*` tags.
2. **Real Edge-Case Bug Caught & Fixed**: During live `compare --cross-check` testing on `ai_01` P2, a candidate whose MLX risk dipped slightly (`4.1 -> 2.7`) while RoBERTa regressed massively (`0.5341 -> 0.9931`, `dRoB = +0.4590`) was initially marked `cooled = True` because `ORIG` was `mlx_only_pass`. Reported to detector engineering, fixed in `_compute_candidate_cooled()` via an explicit RoBERTa-regression guard (`cls_regressed`), covered by new unit tests (`14 passed`), and re-verified live (`cooled = False`, `recommended_candidate = null`).

---

## 5. Side-by-Side Prose Comparison: `v0.2` vs. `v0.3`

### Target 1: `ai_01` (*Bhagavad Gita*)

#### `v0.2` (`MLX PASS`, `PPL 20.55`, `RoBERTa 0.9999 REJECT_AI`, `8` tells / `7 syntax_*`)
> Spanning 700 verses of Hindu scripture, the Bhagavad Gita stages a philosophical dialogue between the warrior prince Arjuna and Lord Krishna, a divine incarnation. Because that exchange probes morality, justice, and the human condition directly, it holds major standing across both philosophical and spiritual literature.
>
> Much of the conversation turns on dharma, an idea uniting personal duty, righteousness, and morality. Overwhelmed at the prospect of fighting his own relatives in the coming battle, Arjuna questions whether engaging in warfare can be righteous. Krishna counters by stressing duty without attachment to outcomes: because Arjuna is a warrior, Krishna explains, he owes it to justice and the social order to fight regardless of personal emotion. The exchange probes those moral tensions closely, insisting that individuals meet their prescribed roles and responsibilities.
>
> The dialogue widens from individual duty to a cosmic struggle between good and evil centered on justice, with Krishna explaining that the battle is not simply physical but spiritual too, an unbroken contest between righteousness and wickedness. He holds that fighting for justice cannot be avoided even when warfare is the price. Readers are left with a direct challenge. They have to weigh their own moral responsibilities and decide whether they will defend what is right when conditions turn harsh.
>
> Desire, attachment, and the search for ultimate truth lie at the heart of how the Bhagavad Gita's dialogue examines the human condition, with Arjuna embodying the everyday pull between emotion and intellect. Krishna urges him to rein in his desires and submit to divine will, placing self-control and detachment at the center of that discipline. Human existence, on this view, stays locked in a lasting contest. Ego-driven desires pull one way; the pursuit of self-realization pulls the other.

#### `v0.3` (`both_pass`: `MLX PASS`, `PPL 21.73`, `RoBERTa 0.0150 PASS`, `0` tells)
> Anyone reading the Bhagavad Gita (700 verses of Hindu scripture) meets a blunt moral problem almost immediately. Arjuna is a warrior prince facing a battle against his own family. The whole situation overwhelms him, and he asks whether fighting this war can be righteous at all. The rest of the text works out his philosophical dialogue with Lord Krishna, who appears as a divine incarnation. Krishna anchors his answer in dharma: personal duty, morality, and what counts as right action. You carry out your duties without getting attached to the results, Krishna tells him. Because Arjuna is a warrior, Krishna explains that he owes it to the social order to fight for justice regardless of personal feelings. People do not get to abandon their prescribed roles and responsibilities. Krishna also treats the war as spiritual as well as physical. Good and evil, in his telling, are in a larger cosmic battle where righteousness never stops opposing wickedness. Fighting for justice is therefore necessary, Krishna states, even if warfare is the only route.
>
> There is more going on here than military ethics, though. Arjuna shows the basic human bind of being pulled between emotion and intellect. That part of the text is really about the human condition: what happens when desire and attachment stand in the way of finding ultimate truth. Krishna is straightforward about what Arjuna must do: keep his desires under control and yield to the divine will. Self-control and detachment are what make that possible. Human life, on Krishna's teaching, stays caught in a lasting fight between ego-driven desires and the effort to reach self-realization.

---

### Target 2: `ai_03` (*FACS in Classrooms*)

#### `v0.2` (`MLX PASS`, **over-cooked `PPL 34.21`**, `RoBERTa 0.5137 REJECT_AI`, `2 syntax_*` tells)
> In the article "Making Mona Lisa Smile," Nick D’Alto examines how modern technology decodes the mechanics behind human facial expressions. Through the Facial Action Coding System (FACS), originally pioneered by psychologist Paul Ekman, computers measure subtle movements in forty-three facial muscles to read emotional states. While this technology has been applied to analyze classic art, animate movies, and detect deception, its potential introduction into schools has raised debate. Using FACS to read student expressions in a classroom would carry clear value because it allows educators to spot struggling students in real time, tailor digital instruction to individual needs, and narrow the communication gap between teachers and quiet learners.
>
> No instructor leading lectures or activities for twenty-five to thirty students can scan every face at once, and embarrassed learners routinely mask their confusion instead of raising a hand to confess that a hard concept lost them. As D’Alto explains, FACS parses expressions into specific "Action Units," which lets software pick up fleeting muscular shifts—microexpressions—that slip past the naked eye. A subtle furrowed brow or tightened lip can then register on the spot, tipping off the teacher that a student is lost before a failed assignment or wider slide sets in. Put plainly, classroom FACS gives teachers an objective gauge of student frustration and confusion.
>
> Digital instruction and educational software stand to shift substantially with FACS built in, drawing on the image-scanning algorithms D’Alto cites that break a portrait like the Mona Lisa into exact percentage readings of happiness, disgust, or neutral contemplation. Wired to a webcam inside coursework software, the same detection pipeline can tell when a learner turns disengaged, frustrated, or bored. When a student’s facial shifts signal mounting anxiety or confusion inside a math module, the platform can automatically ease the pace, supply an explanatory hint, or rephrase the prompt; when boredom and lack of challenge show up instead, it can accelerate the sequence. The payoff is an adaptive learning environment tuned to each student’s exact cognitive and emotional level.
>
> Some critics may argue that emotion-reading systems in schools trespass on student privacy and risk needless surveillance. Other commentators point out that outward expressions do not always match true feelings: a furrowed brow can signal deep concentration rather than someone feeling upset. Sound, responsible implementation handles both concerns. FACS would not be used to punish students, police their thoughts, or hand out grades tied to mood; its sole role would be supportive feedback for educators and learning platforms. Instructors already scan rooms for emotional cues by instinct—this software simply lends an extra pair of eyes when a student needs support.

#### `v0.3` (`both_pass`: `MLX PASS`, **calm `PPL 23.94`**, `RoBERTa 0.0256 PASS`, `0` tells)
> In "Making Mona Lisa Smile," Nick D’Alto looks at how modern software reads human facial expressions. The method builds on the Facial Action Coding System (FACS), first developed by psychologist Paul Ekman, which tracks subtle movements across forty-three facial muscles to infer emotional states. So far, people have used FACS to study classic paintings, animate films, and test for deception, though bringing it into schools is much more contested. Still, classroom FACS has a clear practical case behind it. It can help teachers catch struggling students in real time, adjust digital coursework to what an individual learner needs, and close the gap between instructors and quieter students.
>
> In a typical class of twenty-five to thirty students, no teacher can watch every face while lecturing or running class activities. Many students also hide their confusion because raising a hand to admit they missed a hard concept feels embarrassing. As D’Alto explains, FACS breaks expressions down into specific "Action Units." That lets a computer register microexpressions, the brief muscular shifts that usually escape the naked eye. A slight furrowed brow or tightened lip can flag a lost student right away so the instructor knows before a failed assignment or a longer slide happens. Classroom FACS therefore gives teachers an objective way to notice confusion and frustration.
>
> Digital instruction and educational software could change just as much with FACS built in. D’Alto shows that computer algorithms can already scan an image like the Mona Lisa and output exact percentage readings for happiness, disgust, or neutral contemplation. Put the same system behind a webcam in coursework software, and it can tell when a learner turns bored, frustrated, or disengaged. If a student’s facial cues point to rising anxiety or confusion during a math module, the program can slow down automatically, offer a hint, or rephrase the question. If the student looks bored and unchallenged instead, it can speed the lesson up. That kind of responsive adjustment builds an adaptive learning environment matched to where the student actually is, both cognitively and emotionally.
>
> Critics raise two reasonable worries about bringing emotion-reading software into schools. One objection is privacy: putting this kind of tracking in classrooms could slide into unnecessary surveillance. Another criticism is accuracy, since outward expressions do not always line up with how someone actually feels. A student might furrow their brow out of deep concentration rather than being upset. Responsible implementation can handle both issues. FACS does not belong in grading by mood, punishing students, or policing anyone’s thoughts. Its job should stay strictly limited to supportive feedback for teachers and learning platforms. Teachers already look for emotional cues by instinct, and the software only adds an extra pair of eyes when a student needs help.
