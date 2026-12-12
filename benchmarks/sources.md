# Benchmark Corpus Provenance (`gan_humanizer_benchmark/corpus/`)

All 6 excerpts in this directory were fetched verbatim from live, publicly verifiable online academic papers and peer-reviewed / publicly archived AI-text benchmarks. Zero text was self-written or synthesized by the collector. Each excerpt consists of 3–4 consecutive prose paragraphs (302–494 words) stripped of HTML/XML/LaTeX markup and footnote artifacts while preserving real citations and paragraph breaks.

## Summary Table

| File | Class | Domain | Source / Dataset | Date (<2022 verified) or Generator Model | Paragraphs | Words |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: |
| `human_01_philosophy.md` | Human | Philosophy / Ethics | Stanford Encyclopedia of Philosophy (Fall 2020 Archive) | Substantive revision: **2019-04-19** (Fall 2020 frozen archive; <2022) | 4 | 377 |
| `human_02_cs_ml.md` | Human | CS / ML / NLP | ICLR 2020 / arXiv:1904.09751v2 | Submitted 2019-04-22; final revision: **2020-02-14** (<2022) | 4 | 346 |
| `human_03_social_bio.md` | Human | Social Psychology / HCI | *PLOS ONE* 14(5): e0216290 | Published: **2019-05-14** (<2022) | 3 | 385 |
| `ai_01.md` | AI | Humanities / Philosophy | Ghostbuster (Verma et al., NAACL 2024) | **GPT-3.5-Turbo** (`labels="gpt"`, `domains="essay"`) | 4 | 302 |
| `ai_02.md` | AI | CS / ML Research Paper | Sakana AI *The AI Scientist* (Lu et al., 2024) | **GPT-4o** (Appendix D.3, iteration 14 run) | 4 | 354 |
| `ai_03.md` | AI | Psychology / EdTech Essay | DropSlop Research (Zenodo, 2026) | **Gemini 3.8 Flash** (`gemini-3.8-flash`) | 4 | 494 |

---

## Human Pre-2022 Published Academic Papers

### 1. `human_01_philosophy.md`
- **Title**: *Moral Luck*
- **Author**: Dana K. Nelkin
- **Publication / Venue**: *The Stanford Encyclopedia of Philosophy* (Fall 2020 Frozen Edition)
- **Source URL**: https://plato.stanford.edu/archives/fall2020/entries/moral-luck/
- **Publication Date**: First published 2004-01-26; substantive revision **2019-04-19**; frozen in the Fall 2020 SEP archive (strictly pre-2022).
- **Excerpt Location**: Section 4.2 (*Acceptance*), paragraphs 1–4 (consecutive).
- **Cleaning**: Stripped HTML tags and decoded HTML entities; preserved all original prose and citations (`Browne (1992)`, `Nagel`, `Williams`, `Zimmerman`).
- **Counts**: 4 paragraphs, 377 words.

### 2. `human_02_cs_ml.md`
- **Title**: *The Curious Case of Neural Text Degeneration*
- **Authors**: Ari Holtzman, Jan Buys, Li Du, Maxwell Forbes, and Yejin Choi
- **Publication / Venue**: International Conference on Learning Representations (ICLR 2020) / arXiv:1904.09751v2
- **Source URL**: https://arxiv.org/abs/1904.09751 (HTML rendering fetched from https://ar5iv.labs.arxiv.org/html/1904.09751)
- **Publication Date**: Submitted 2019-04-22; final revision (v2) **2020-02-14** (strictly pre-2022).
- **Excerpt Location**: Section 1 (*Introduction*), paragraphs 1–4 (consecutive).
- **Cleaning**: Stripped HTML/MathML duplicate annotation nodes and inline footnote marker/URL (`https://openai.com/blog/better-language-models/`) after "GPT-2."; preserved all original prose, section cross-reference (`§3.1`), and citations (`Fan et al., 2018; Holtzman et al., 2018; Radford et al., 2019`).
- **Counts**: 4 paragraphs, 346 words.

### 3. `human_03_social_bio.md`
- **Title**: *Social interaction in augmented reality*
- **Authors**: Mark Roman Miller, Hanseul Jun, Fernanda Herrera, Jacob Yu Villa, Greg Welch, and Jeremy N. Bailenson
- **Publication / Venue**: *PLOS ONE* 14(5): e0216290
- **Source URL**: https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0216290 (JATS XML fetched directly from https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0216290&type=manuscript)
- **Publication Date**: Published **2019-05-14** (strictly pre-2022).
- **Excerpt Location**: *Introduction*, paragraphs 1–3 (consecutive).
- **Cleaning**: Extracted pure `<p>` text from official publisher JATS XML; preserved all original prose and bracketed citations (`[1,2]`, `[3]`).
- **Counts**: 3 paragraphs, 385 words.

---

## Real Online AI-Generated Academic Papers & Essays

### 4. `ai_01.md`
- **Dataset / Paper**: *Ghostbuster: Detecting Text Ghostwritten by Large Language Models* (Vivek Verma, Eve Fleisig, Nicholas Tomlin, and Dan Klein, NAACL 2024; official repo `vivek3141/ghostbuster-data`, HuggingFace mirror `chekahchek/ai6127-ghostbuster`).
- **Topic**: College humanities / philosophy essay on the *Bhagavad Gita* (dharma, justice, and the human condition).
- **Source URL**: https://huggingface.co/datasets/chekahchek/ai6127-ghostbuster (Datasets Server row URL: `https://datasets-server.huggingface.co/rows?dataset=chekahchek/ai6127-ghostbuster&config=default&split=test&offset=1&length=1`; original repo: https://github.com/vivek3141/ghostbuster-data)
- **Generator Model / Source**: **GPT-3.5-Turbo** (Ghostbuster `essay` domain, `split="test"`, row `idx=1`, `labels="gpt"`).
- **Excerpt Location**: Paragraphs 1–4 of the 6-paragraph essay (consecutive).
- **Cleaning**: Normalized paragraph breaks to blank-line-separated markdown paragraphs; verbatim prose.
- **Counts**: 4 paragraphs, 302 words.

### 5. `ai_02.md`
- **Paper / Repository**: *GAN-Enhanced Diffusion: Boosting Sample Quality and Diversity*, autonomously generated paper from Sakana AI's *The AI Scientist: Towards Fully Automated Open-Ended Scientific Discovery* (Chris Lu et al., 2024, arXiv:2408.06292, Appendix D.3).
- **Topic**: Computer Science / Machine Learning research paper (*Related Work* on diffusion models, GANs, and hybrid generative architectures).
- **Source URL**: https://github.com/SakanaAI/AI-Scientist/blob/main/example_papers/gan_diffusion/latex/template.tex (raw source: https://raw.githubusercontent.com/SakanaAI/AI-Scientist/main/example_papers/gan_diffusion/latex/template.tex ; paper provenance: https://arxiv.org/html/2408.06292v1#A4.SS3)
- **Generator Model / Source**: **GPT-4o** (confirmed in arXiv:2408.06292 Appendix D.3: *"This idea was proposed in the 14th iteration of a GPT-4o run."*).
- **Excerpt Location**: `\section{Related Work}`, paragraphs 2–5 (consecutive).
- **Cleaning**: Resolved `\citep{...}` and `\citet{...}` LaTeX citation commands verbatim into author-year format from the paper's own embedded `references.bib` (`(Ho et al., 2020)`, `(Karras et al., 2022)`, `Goodfellow et al. (2014)`, `(Tiago et al., 2024)`, `Song et al. (2020)`, `(Kotelnikov et al., 2022)`); zero changes to prose.
- **Counts**: 4 paragraphs, 354 words.

### 6. `ai_03.md`
- **Dataset / Study**: *Signs of AI writing named by AI-cited guides, counted in 15,594 pre-ChatGPT student essays and 600 AI essays* (DropSlop Research, Version 1.0, December 2026; CC BY 4.0).
- **Topic**: Cognitive / Educational Psychology argumentative essay on Paul Ekman's Facial Action Coding System (FACS) in classroom settings (PERSUADE 2.0 prompt: `"Facial action coding system"`).
- **Source URL**: https://doi.org/10.5281/zenodo.25022962 and HuggingFace mirror https://huggingface.co/datasets/dropslop/ai-tells-student-essays (Datasets Server row URL: `https://datasets-server.huggingface.co/rows?dataset=dropslop/ai-tells-student-essays&config=ai_essays&split=train&offset=58&length=1`)
- **Generator Model / Source**: **Gemini 3.8 Flash** (`model="gemini-3.8-flash"`, `id="gemini-3.8-flash|Facial action coding system|0"`, `config="ai_essays"`, `split="train"`, row `idx=58`, generated 2026-12-09).
- **Excerpt Location**: Paragraphs 1–4 of the 5-paragraph essay (consecutive).
- **Cleaning**: Verbatim prose with normalized paragraph separation.
- **Counts**: 4 paragraphs, 494 words.
