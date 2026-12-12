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

# Score calibrated against your own writing sample (also emits stylometric_distance)
"$DETECTOR_PY" "$DETECTOR_SCRIPT" score --file essay.md --sample my_sample.md --json

# Rank Best-of-3 rewrites for paragraph k with O(1) capped left context (single model load, ~1.1s even on 5,000-word theses)
"$DETECTOR_PY" "$DETECTOR_SCRIPT" compare \
  --doc essay.md --paragraph 2 \
  --candidates candA.txt candB.txt candC.txt --max-prefix-tokens 512 --json

# Optional stronger 3B model pair
"$DETECTOR_PY" "$DETECTOR_SCRIPT" score --file essay.md --preset strong --json
```

### 3. Running Automated Tests

```bash
# Fast zero-model unit & regression tests (< 1s)
"$HOME/.agents/skills/gan-humanizer/.venv/bin/python" -m pytest tests/test_ai_detector.py -m "not mlx" -v

# Full suite including live 5,000-word MLX timing & RoBERTa --cross-check tests
"$HOME/.agents/skills/gan-humanizer/.venv/bin/python" -m pytest tests/test_ai_detector.py -v
```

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

### Live Multi-Round Cooling & Cross-Detector Transfer (3 Real Online AI Papers)

| Real AI Paper (Model) | Baseline (`v0`) | Final (`v2`, MLX) | Final (`v2`, RoBERTa `--cross-check`) | Fidelity |
| :--- | :--- | :--- | :--- | :--- |
| **CS/ML (*GAN-Enhanced Diffusion*, GPT-4o, 6 cites)** | `REJECT_AI` (Risk `88.5`, RoB `0.9999`) | **`PASS`** (Risk `18.0`, PPL `16.72`, >1k `2.05%`) | **`PASS` (`0.0237`, `both_pass`)** | **18/18 warrants & 6/6 cites** |
| **Psychology/EdTech (*FACS*, Gemini 3.8 Flash)** | `REJECT_AI` (Risk `42.6`, RoB `0.9999`) | **`PASS`** (Risk `0.0`, PPL `34.21`, 0 tells) | `0.5137` (`-0.486`, razor-edge) | **100% warrants & cites** |
| **Humanities (*Bhagavad Gita*, GPT-3.5-Turbo)** | `REJECT_AI` (Risk `82.6`, RoB `0.9999`) | **`PASS`** (Risk `8.4`, PPL `20.55`, >1k `1.41%`) | `0.9999` (`mlx_only_pass` — caught by `--cross-check`!) | **16/16 warrants** |

Full methodology, tables, and side-by-side excerpts:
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
│       ├── SKILL.md                  # Agent Skill workflow (Gemini 4 rewriter + MLX + RoBERTa gates)
│       └── scripts/
│           └── ai_detector.py        # Offline MLX Binoculars + RoBERTa cross-check + sweet-spot CLI
├── tests/
│   └── test_ai_detector.py           # Automated pytest unit + live MLX/RoBERTa integration suite
└── benchmarks/
    ├── eval_corpus.py                # Reproducible N=56 multi-cohort train/test evaluator
    ├── sources_v2.md                 # Provenance for all 56 real online docs (pre-2022 + ESL + 6 LLMs)
    ├── large_benchmark_report.md     # v0.2 held-out evaluation + cross-detector transfer analysis
    ├── sources.md                    # Provenance for the initial 6-paper benchmark
    ├── detector_benchmark.md         # v0.1 before/after calibration evaluation
    ├── multi_round_report.md         # Multi-round cooling on GPT-4o & GPT-3.5 real papers
    └── hardening_report.md           # Regression checks + live Gemini 4 run on Gemini 3.8 Flash paper
```

---

## Disclaimer

The local MLX detector (`Qwen2.5-1.5B` / `3B`) is an offline statistical predictability proxy modeled on published Binoculars, Perplexity, GLTR, and sliding-window principles. It does not guarantee any specific score on proprietary third-party detectors (such as Turnitin or GPTZero). Always review generated edits carefully to verify accuracy, citations, and compliance with your institution's academic integrity policies.

## License

[MIT](LICENSE)
