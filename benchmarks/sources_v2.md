# Large-Scale Benchmark Corpus Provenance (v0.2)

Total documents: **56** (deterministic 50/50 train/test split within each cohort and AI model family).

| ID | Cohort | Split | Generator / Origin | Words | Source Reference |
| :--- | :--- | :---: | :--- | ---: | :--- |
| `human_pub_01_sep` | `human_academic` | `train` | `human_published_pre2022` | 377 | SEP 2019/2020 Nelkin Moral Luck |
| `human_pub_02_iclr` | `human_academic` | `test` | `human_published_pre2022` | 346 | ICLR 2020 Holtzman et al. |
| `human_pub_03_plos` | `human_academic` | `train` | `human_published_pre2022` | 385 | PLOS ONE 2019 Miller et al. |
| `human_gb_300` | `human_academic` | `test` | `human_essay_pre2022` | 353 | HF chekahchek/ai6127-ghostbuster test idx=300 (essay/human) |
| `human_gb_301` | `human_academic` | `train` | `human_essay_pre2022` | 450 | HF chekahchek/ai6127-ghostbuster test idx=301 (essay/human) |
| `human_gb_302` | `human_academic` | `test` | `human_essay_pre2022` | 454 | HF chekahchek/ai6127-ghostbuster test idx=302 (essay/human) |
| `human_gb_303` | `human_academic` | `train` | `human_essay_pre2022` | 407 | HF chekahchek/ai6127-ghostbuster test idx=303 (essay/human) |
| `human_gb_304` | `human_academic` | `test` | `human_essay_pre2022` | 437 | HF chekahchek/ai6127-ghostbuster test idx=304 (essay/human) |
| `human_gb_305` | `human_academic` | `train` | `human_essay_pre2022` | 411 | HF chekahchek/ai6127-ghostbuster test idx=305 (essay/human) |
| `human_gb_306` | `human_academic` | `test` | `human_essay_pre2022` | 434 | HF chekahchek/ai6127-ghostbuster test idx=306 (essay/human) |
| `human_gb_307` | `human_academic` | `train` | `human_essay_pre2022` | 424 | HF chekahchek/ai6127-ghostbuster test idx=307 (essay/human) |
| `human_gb_308` | `human_academic` | `test` | `human_essay_pre2022` | 282 | HF chekahchek/ai6127-ghostbuster test idx=308 (essay/human) |
| `human_gb_309` | `human_academic` | `train` | `human_essay_pre2022` | 429 | HF chekahchek/ai6127-ghostbuster test idx=309 (essay/human) |
| `human_gb_310` | `human_academic` | `test` | `human_essay_pre2022` | 415 | HF chekahchek/ai6127-ghostbuster test idx=310 (essay/human) |
| `human_esl_0` | `human_esl` | `train` | `human_esl_pre2022` | 261 | HF tcapelle/feedback-prize-english-language-learning-fluency train idx=0 (text_id=0016926B079C) |
| `human_esl_1` | `human_esl` | `test` | `human_esl_pre2022` | 325 | HF tcapelle/feedback-prize-english-language-learning-fluency train idx=1 (text_id=0022683E9EA5) |
| `human_esl_3` | `human_esl` | `train` | `human_esl_pre2022` | 464 | HF tcapelle/feedback-prize-english-language-learning-fluency train idx=3 (text_id=003885A45F42) |
| `human_esl_5` | `human_esl` | `test` | `human_esl_pre2022` | 328 | HF tcapelle/feedback-prize-english-language-learning-fluency train idx=5 (text_id=004AC288D833) |
| `human_esl_6` | `human_esl` | `train` | `human_esl_pre2022` | 431 | HF tcapelle/feedback-prize-english-language-learning-fluency train idx=6 (text_id=005661280443) |
| `human_esl_7` | `human_esl` | `test` | `human_esl_pre2022` | 388 | HF tcapelle/feedback-prize-english-language-learning-fluency train idx=7 (text_id=008DDDDD8E8D) |
| `human_esl_8` | `human_esl` | `train` | `human_esl_pre2022` | 400 | HF tcapelle/feedback-prize-english-language-learning-fluency train idx=8 (text_id=009BCCC61C2A) |
| `human_esl_9` | `human_esl` | `test` | `human_esl_pre2022` | 396 | HF tcapelle/feedback-prize-english-language-learning-fluency train idx=9 (text_id=009F4E9310CB) |
| `human_esl_10` | `human_esl` | `train` | `human_esl_pre2022` | 315 | HF tcapelle/feedback-prize-english-language-learning-fluency train idx=10 (text_id=00B21F9B726F) |
| `human_esl_11` | `human_esl` | `test` | `human_esl_pre2022` | 412 | HF tcapelle/feedback-prize-english-language-learning-fluency train idx=11 (text_id=00BCADB373EF) |
| `human_esl_14` | `human_esl` | `train` | `human_esl_pre2022` | 364 | HF tcapelle/feedback-prize-english-language-learning-fluency train idx=14 (text_id=011AAA636F11) |
| `human_esl_15` | `human_esl` | `test` | `human_esl_pre2022` | 300 | HF tcapelle/feedback-prize-english-language-learning-fluency train idx=15 (text_id=01350DF42AED) |
| `human_esl_16` | `human_esl` | `train` | `human_esl_pre2022` | 399 | HF tcapelle/feedback-prize-english-language-learning-fluency train idx=16 (text_id=01405C3C569D) |
| `human_esl_17` | `human_esl` | `test` | `human_esl_pre2022` | 415 | HF tcapelle/feedback-prize-english-language-learning-fluency train idx=17 (text_id=01501F95B8B2) |
| `ai_gpt35_0` | `ai_multi` | `train` | `gpt-3.5-turbo` | 471 | HF chekahchek/ai6127-ghostbuster test idx=0 (essay/gpt) |
| `ai_gpt35_1` | `ai_multi` | `test` | `gpt-3.5-turbo` | 471 | HF chekahchek/ai6127-ghostbuster test idx=1 (essay/gpt) |
| `ai_gpt35_2` | `ai_multi` | `train` | `gpt-3.5-turbo` | 280 | HF chekahchek/ai6127-ghostbuster test idx=2 (essay/gpt) |
| `ai_gpt35_3` | `ai_multi` | `test` | `gpt-3.5-turbo` | 478 | HF chekahchek/ai6127-ghostbuster test idx=3 (essay/gpt) |
| `ai_gpt4o_sakana` | `ai_multi` | `train` | `gpt-4o` | 354 | Sakana AI Scientist (arXiv:2408.06292) GAN-Enhanced Diffusion Related Work |
| `ai_claude-sonnet-5-5_0` | `ai_multi` | `train` | `claude-sonnet-5-5` | 399 | HF dropslop/ai-tells-student-essays ai_essays idx=0 (model=claude-sonnet-5-5, prompt="A Cowboy Who Rode the Waves") |
| `ai_claude-sonnet-5-5_1` | `ai_multi` | `test` | `claude-sonnet-5-5` | 389 | HF dropslop/ai-tells-student-essays ai_essays idx=1 (model=claude-sonnet-5-5, prompt="A Cowboy Who Rode the Waves") |
| `ai_claude-sonnet-5-5_2` | `ai_multi` | `train` | `claude-sonnet-5-5` | 459 | HF dropslop/ai-tells-student-essays ai_essays idx=2 (model=claude-sonnet-5-5, prompt="A Cowboy Who Rode the Waves") |
| `ai_claude-sonnet-5-5_3` | `ai_multi` | `test` | `claude-sonnet-5-5` | 448 | HF dropslop/ai-tells-student-essays ai_essays idx=3 (model=claude-sonnet-5-5, prompt="A Cowboy Who Rode the Waves") |
| `ai_claude-sonnet-5-5_4` | `ai_multi` | `train` | `claude-sonnet-5-5` | 451 | HF dropslop/ai-tells-student-essays ai_essays idx=4 (model=claude-sonnet-5-5, prompt="A Cowboy Who Rode the Waves") |
| `ai_gpt-5_4-mini_12` | `ai_multi` | `train` | `gpt-5.4-mini` | 357 | HF dropslop/ai-tells-student-essays ai_essays idx=12 (model=gpt-5.4-mini, prompt="A Cowboy Who Rode the Waves") |
| `ai_gpt-5_4-mini_13` | `ai_multi` | `test` | `gpt-5.4-mini` | 447 | HF dropslop/ai-tells-student-essays ai_essays idx=13 (model=gpt-5.4-mini, prompt=Car-free cities) |
| `ai_claude-haiku-5-5_14` | `ai_multi` | `train` | `claude-haiku-5-5` | 463 | HF dropslop/ai-tells-student-essays ai_essays idx=14 (model=claude-haiku-5-5, prompt=Cell phones at school) |
| `ai_gpt-5_4-mini_15` | `ai_multi` | `train` | `gpt-5.4-mini` | 345 | HF dropslop/ai-tells-student-essays ai_essays idx=15 (model=gpt-5.4-mini, prompt=Cell phones at school) |
| `ai_claude-haiku-5-5_16` | `ai_multi` | `test` | `claude-haiku-5-5` | 411 | HF dropslop/ai-tells-student-essays ai_essays idx=16 (model=claude-haiku-5-5, prompt="A Cowboy Who Rode the Waves") |
| `ai_gpt-5_4-mini_18` | `ai_multi` | `test` | `gpt-5.4-mini` | 306 | HF dropslop/ai-tells-student-essays ai_essays idx=18 (model=gpt-5.4-mini, prompt=Community service) |
| `ai_claude-haiku-5-5_19` | `ai_multi` | `train` | `claude-haiku-5-5` | 470 | HF dropslop/ai-tells-student-essays ai_essays idx=19 (model=claude-haiku-5-5, prompt=Car-free cities) |
| `ai_claude-haiku-5-5_20` | `ai_multi` | `test` | `claude-haiku-5-5` | 432 | HF dropslop/ai-tells-student-essays ai_essays idx=20 (model=claude-haiku-5-5, prompt=Community service) |
| `ai_gemini-3_8-flash_22` | `ai_multi` | `train` | `gemini-3.8-flash` | 461 | HF dropslop/ai-tells-student-essays ai_essays idx=22 (model=gemini-3.8-flash, prompt="A Cowboy Who Rode the Waves") |
| `ai_gpt-5_4-mini_23` | `ai_multi` | `train` | `gpt-5.4-mini` | 446 | HF dropslop/ai-tells-student-essays ai_essays idx=23 (model=gpt-5.4-mini, prompt=Distance learning) |
| `ai_gemini-3_8-flash_24` | `ai_multi` | `test` | `gemini-3.8-flash` | 417 | HF dropslop/ai-tells-student-essays ai_essays idx=24 (model=gemini-3.8-flash, prompt=Cell phones at school) |
| `ai_gemini-3_8-flash_27` | `ai_multi` | `train` | `gemini-3.8-flash` | 467 | HF dropslop/ai-tells-student-essays ai_essays idx=27 (model=gemini-3.8-flash, prompt=Car-free cities) |
| `ai_gemini-3_8-flash_29` | `ai_multi` | `test` | `gemini-3.8-flash` | 399 | HF dropslop/ai-tells-student-essays ai_essays idx=29 (model=gemini-3.8-flash, prompt=Community service) |
| `ai_gemini-3_8-flash_32` | `ai_multi` | `train` | `gemini-3.8-flash` | 348 | HF dropslop/ai-tells-student-essays ai_essays idx=32 (model=gemini-3.8-flash, prompt=Distance learning) |
| `gib_01` | `gibberish` | `train` | `synthetic_gibberish` | 60 | Thesaurus-salad philosophy trap #1 |
| `gib_02` | `gibberish` | `test` | `synthetic_gibberish` | 57 | Thesaurus-salad CS/ML trap #2 |
| `gib_03` | `gibberish` | `train` | `synthetic_gibberish` | 57 | Broken-syntax word-salad trap #3 |
| `gib_04` | `gibberish` | `test` | `synthetic_gibberish` | 53 | Over-synonymized biology trap #4 |
