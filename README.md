# GAN Humanizer

An **AI-detection-first GAN + RSI humanization workflow and offline Apple Silicon MLX next-token predictability detector**, packaged as an Agent Skill (`~/.agents/skills/gan-humanizer`) and standalone Python CLI.

Instead of doing a single lazy rewrite and hoping it sounds less robotic, `gan-humanizer` pairs a **real local next-token predictability discriminator** (dual-model Binoculars + Perplexity + GLTR token-rank bands + sentence-level surprisal burstiness + anti-gibberish ceiling) with **Best-of-3 hot-paragraph rewriting** and an **isolated Two-Tier Fidelity judge** that locks every claim, warrant, attribution, and citation.

---

## How It Works

```text
v0 (Input Text)
 │  Step 0: Freeze semantic-only warrants.md (claims, warrants, attributions, citations — NOT wording)
 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Bounded GAN + RSI Loop (Default: max 4 rounds)                         │
│                                                                         │
│  1. Local MLX Detector Hard Gate (ai_detector.py score)                 │
│     • Scores every paragraph & sliding window on Apple Silicon (~1.2s)  │
│     • Rejects AI-predictable hot zones (REJECT_AI) AND gibberish /      │
│       thesaurus salad (REJECT_GIBBERISH, >1000-rank ceiling)            │
│     • Leaves PASS paragraphs untouched                                  │
│                                                                         │
│  2. Hot-Zone Best-of-3 Rewriting (Gemini 4 recommended)                 │
│     • Variant A: Logic / clause inversion                               │
│     • Variant B: High density + clustered burstiness                    │
│     • Variant C: Non-default accurate verbs + stripped connectives      │
│                                                                         │
│  3. In-Context Pareto Selection + Two-Tier Fidelity Gate                │
│     • ai_detector.py compare --doc <current> --paragraph <k> ranks all  │
│       3 variants in ~1.1s with exact left-context conditioning          │
│     • Isolated D_fidelity audits against warrants.md:                   │
│       HARD VETO on dropped warrants/attributions/citations or awkward   │
│       prose; ALLOWED on reordered clauses, cut connectives, natural     │
│       pronouns, varied rhythm                                           │
│     • Non-destructive RSI versioning (v0, v1, v2...) + ledger.md        │
│                                                                         │
│  4. Step 4.5 Post-all_pass Lexical Sweep                                │
│     • Cleans residual clichés (lexical_tells) gated by compare +        │
│       D_fidelity so polish never re-heats a passing paragraph           │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Requirements

- **macOS on Apple Silicon (`arm64`)** (uses [MLX / `mlx-lm`](https://github.com/ml-explore/mlx-lm) for fast offline logprob scoring)
- **Python 3.10+**
- ~1.8 GB disk cache on first run for the default `--preset fast` 4-bit MLX model pair:
  - Performer (Instruct): `mlx-community/Qwen2.5-1.5B-Instruct-4bit`
  - Observer (Base): `mlx-community/Qwen2.5-1.5B-4bit`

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

# Score a document (per-paragraph + Turnitin-style sliding windows + lexical tells + echo overlap)
"$DETECTOR_PY" "$DETECTOR_SCRIPT" score --file essay.md --json

# Score calibrated against your own writing sample (also emits stylometric_distance)
"$DETECTOR_PY" "$DETECTOR_SCRIPT" score --file essay.md --sample my_sample.md --json

# Rank Best-of-3 rewrites for paragraph k with full preceding context (single model load, ~1.1s)
"$DETECTOR_PY" "$DETECTOR_SCRIPT" compare \
  --doc essay.md --paragraph 2 \
  --candidates candA.txt candB.txt candC.txt --json

# Optional stronger 3B model pair
"$DETECTOR_PY" "$DETECTOR_SCRIPT" score --file essay.md --preset strong --json
```

---

## Real-Paper Benchmark Results

Evaluated on **6 verbatim online academic excerpts** ([`benchmarks/sources.md`](benchmarks/sources.md)): 3 strictly pre-2022 published human papers (Stanford Encyclopedia of Philosophy 2019/2020, ICLR 2020, *PLOS ONE* 2019) vs. 3 public online AI-generated academic texts (GPT-3.5-Turbo Ghostbuster, GPT-4o Sakana AI Scientist, Gemini 3.8 Flash DropSlop).

### Detector Accuracy (`--preset fast`, warm runtime `1.0–1.4s` / doc)

| Metric | Result |
| :--- | :--- |
| Pre-2022 Human Doc Gate FPR | **0 / 3 (0.0%)** |
| Pre-2022 Human Paragraph FPR | **0 / 11 (0.0%)** |
| Online AI Doc Gate TPR (Recall) | **3 / 3 (100.0%)** |
| Online AI Paragraph TPR (Recall) | **11 / 12 (91.7%)** |
| Gibberish False Positives (`>1000` rank ceiling) | **0 / 23 (0.0%)** |

### Live Multi-Round Cooling Across 3 Real Online AI Papers

| Real AI Paper (Model) | Baseline (`v0`) | Final (`v2`) | Fidelity |
| :--- | :--- | :--- | :--- |
| **CS/ML (*GAN-Enhanced Diffusion*, GPT-4o, 6 citations)** | `REJECT_AI` (`4/4` hot, Risk `88.5`, PPL `4.31`, Top-10% `93.2%`) | **`PASS`** (`0/4` hot, Risk **`18.0`**, PPL `16.72`, Top-10% `72.4%`, >1k `2.05%`) | **18/18 warrants & 6/6 citations intact** |
| **Humanities (*Bhagavad Gita*, GPT-3.5-Turbo)** | `REJECT_AI` (`4/4` hot, Risk `82.6`, PPL `4.71`, Top-10% `91.7%`) | **`PASS`** (`0/4` hot, Risk **`8.4`**, PPL `20.55`, Top-10% `71.8%`, >1k `1.41%`) | **16/16 warrants & attributions intact** |
| **Psychology/EdTech (*FACS*, Gemini 3.8 Flash)** | `REJECT_AI` (`3/4` hot, Risk `42.6`, PPL `11.26`, Top-10% `81.4%`, 4 tells) | **`PASS`** (`0/4` hot, Risk **`0.0`**, PPL `34.21`, Top-10% `65.4%`, >1k `2.50%`, **0 tells**) | **100% warrants & citations intact** |

Full tables, methodology, and side-by-side before/after excerpts:
- [`benchmarks/detector_benchmark.md`](benchmarks/detector_benchmark.md)
- [`benchmarks/multi_round_report.md`](benchmarks/multi_round_report.md)
- [`benchmarks/hardening_report.md`](benchmarks/hardening_report.md)

---

## Repository Structure

```text
gan-humanizer/
├── README.md
├── LICENSE
├── requirements.txt
├── install.sh
├── skills/
│   └── gan-humanizer/
│       ├── SKILL.md                  # Agent Skill workflow (Gemini 4 rewriter + GAN/RSI gates)
│       └── scripts/
│           └── ai_detector.py        # Offline MLX Binoculars + GLTR + Burstiness + Lexical/Echo CLI
└── benchmarks/
    ├── sources.md                    # Provenance & URLs for the 6-paper real evaluation corpus
    ├── detector_benchmark.md         # Before vs. After calibration evaluation
    ├── multi_round_report.md         # Multi-round cooling on GPT-4o & GPT-3.5 real papers
    └── hardening_report.md           # Regression checks + live Gemini 4 run on Gemini 3.8 Flash paper
```

---

## Disclaimer

The local MLX detector (`Qwen2.5-1.5B` / `3B`) is an offline statistical predictability proxy modeled on published Binoculars, Perplexity, GLTR, and sliding-window principles. It does not guarantee any specific score on proprietary third-party detectors (such as Turnitin or GPTZero). Always review generated edits carefully to verify accuracy, citations, and compliance with your institution's academic integrity policies.

## License

[MIT](LICENSE)
