# Build Log

How the project was built, step by step (oldest first).

## Key decisions

| Decision | Choice | Reason |
| --- | --- | --- |
| Training text | Chapters, exercises, appendix, Selected Answers | Index, references and bibliographic notes are citation lists that would add noise and lower quality |
| Tokenizer | Byte-level BPE written from scratch, vocab 4,096 | Shows the tokenization step itself; vocab sized to a 229k-token corpus |
| Model code | Own PyTorch implementation, nanoGPT-style | Every line can be explained |
| Code structure | `src/slm` package, one class per stage, thin notebooks | Class diagram maps directly onto the code |
| Compute | Google Colab, free T4 GPU | Laptop GPU (Intel Arc) has no CUDA support for this workflow |
| Code delivery | GitHub repo cloned in each Colab notebook | Version control, clean notebooks |
| Data and checkpoints | Google Drive `MyDrive/OOAD_SLM/` | Survives Colab disconnects; book text stays out of git (copyrighted) |
| Side project | Fine-tune SmolLM2-135M on the same text in `finetune_smollm/` | Compares pretraining from scratch with fine-tuning |

## Log

| # | Step | What was done |
| --- | --- | --- |
| 0 | Inspection | PDF has a clean text layer, no bookmarks; book page 1 = PDF page 19; Index starts at PDF page 487. |
| 1 | Extraction | `PdfExtractor` with PyMuPDF. Font analysis showed body text in Times and headers, page numbers and figure labels in Helvetica, so Helvetica-dominated blocks are dropped. Kept PDF pages 19–486 (Chapter 1 to end of Selected Answers). Result: 994k characters, 157k words. |
| 2 | Cleaning | `TextCleaner`: drops Bibliographic Notes and References sections, NFKC normalisation (ligatures), ASCII quotes and dashes, joins line-end hyphenation, removes spaces before punctuation. |
| 3 | Tokenizer | Byte-level BPE from scratch (`BPETokenizer`): GPT-2 regex pre-tokenization, 3,839 merges + one end-of-text special token = 4,096 vocab. Trains in about 5 s with incremental pair counting. 229,214 tokens total, 4.34 characters per token. Lossless round trip verified. |
| 4 | Dataset | Corpus encoded to uint16 `train.bin` / `val.bin`. Every 10th 2,048-token block goes to validation so both splits cover all chapters: 206,686 train and 22,528 validation tokens. |
| 5 | Config | `ModelConfig` and `TrainConfig` dataclasses; saved to `run_config.json` with each run. |
| 6 | Model | `GPT`: 6 layers, 6 heads, 384-dim embeddings, context 256, dropout 0.2, pre-norm blocks, weight tying, GPT-2 initialisation. 12.29M parameters. |
| 7 | Trainer | AdamW (decay on 2-D weights only), linear warmup 100 steps + cosine decay 6e-4 → 6e-5, gradient clipping 1.0, fp16 autocast with GradScaler on T4, `best.pt` / `last.pt` checkpoints, early stopping after 8 evaluations without improvement, resume support. |
| 8 | Evaluator | Mean loss over fixed-seed batches per split; perplexity = exp(loss). |
| 9 | Generator | Autoregressive sampling with temperature and top-k, context cropped to `block_size`. |
| 10 | Smoke test | `tests/test_smoke.py`: tiny 2-layer model trains 40 steps on CPU, loss falls from 8.32 to 7.65, resumes from `last.pt`, generates text. Fixed a duplicate evaluation entry after resume. |
| 11 | Colab notebooks | `01_data_preparation`, `02_training`, `03_evaluation_and_generation`. Each clones the repo and reads/writes `MyDrive/OOAD_SLM/`. |
| 12 | Notebook check | All cells of the three notebooks executed locally with a tiny config; only the Colab setup cell was swapped for local paths. |
| 13 | Comparable metric | Notebook 03 saves `results/scratch.json` with bits per character: loss and perplexity depend on the tokenizer and cannot be compared across models. |
| 14 | Side-project notebook | `finetune_smollm/finetune_smollm2.ipynb`: loads SmolLM2-135M, same interleaved 90/10 split in 512-token blocks, evaluates before fine-tuning, full fine-tune for 3 epochs at lr 5e-5 with the Hugging Face Trainer, evaluates after, compares with the scratch model, generates side by side. |
| 15 | Side-project smoke test | Run end to end with a tiny random Llama model and a locally trained tokenizer standing in for SmolLM2. Fixed `warmup_ratio` (removed in transformers v5) by computing warmup steps explicitly. |
| 16 | Colab training runs | All four notebooks run on Colab (T4). Scratch GPT: best validation loss 4.29 at step 700, early stop at step 1,500 after 10.8 min; final evaluation: val loss 4.27, perplexity 71.8, 1.42 bits/char. Fine-tuned SmolLM2-135M: val loss 2.47, perplexity 11.9, 0.76 bits/char. |
| 17 | Baseline | SmolLM2-135M before fine-tuning: val loss 2.715, perplexity 15.1, 0.829 bits/char. Fine-tuning: 138 steps in 1 min 54 s, val loss 2.519 → 2.477 → 2.474. |
| 18 | UML diagrams | Ten PlantUML diagrams in `design/`: use case, domain class, design class (mirrors `src/slm`), three sequence, activity, state, component, deployment. Rendered with PlantUML + Graphviz and reviewed visually. |
| 19 | Analysis and design document | `docs/analysis-and-design.md`: ten sections following the textbook's process (system conception, domain and application analysis, system design, class design), with 13 functional and 9 non-functional requirements, use case descriptions, 10 test cases and results. |
| 20 | Final verification | Fresh clone: corpus rebuilt byte-identical (994,093 chars, 229,214 tokens), smoke test passed, all 4 notebooks valid and compiling, no book text or data tracked in git. Design class diagram checked against the code by script; added `GPT._init_weights` and `TokenDataset.__len__`. All 10 PlantUML sources render. Report figures re-derived from the saved results; SmolLM2 2T-token figure checked against its model card. |
| 21 | Public release | Added `docs/`, MIT license and a portfolio README; notebook setup works without a GitHub token now that the repo is public. |
