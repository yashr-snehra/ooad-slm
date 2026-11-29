# OOAD SLM — a small language model trained from scratch on one textbook

A GPT-style small language model (~12M parameters) trained end to end on
*Object-Oriented Modeling and Design with UML* (Blaha & Rumbaugh, 2nd ed.).
Every stage of the pipeline is implemented in this repository: text extraction,
cleaning, a byte-level BPE tokenizer, dataset preparation, the transformer,
the training loop, evaluation and text generation.

## Pipeline

| # | Stage | Code | Notebook |
|---|---|---|---|
| 1 | Data collection (PDF → text) | `src/slm/corpus.py` · `PdfExtractor` | 01 |
| 2 | Cleaning | `src/slm/corpus.py` · `TextCleaner` | 01 |
| 3 | Tokenization (BPE, vocab 4,096) | `src/slm/tokenizer.py` · `BPETokenizer` | 01 |
| 4 | Dataset preparation (train/val split) | `src/slm/dataset.py` · `TokenDataset` | 01 |
| 5 | Model (decoder-only transformer) | `src/slm/model.py` · `GPT` | 02 |
| 6 | Training (AdamW, warmup + cosine LR, checkpoints) | `src/slm/trainer.py` · `Trainer` | 02 |
| 7 | Evaluation (loss, perplexity) | `src/slm/evaluator.py` · `Evaluator` | 03 |
| 8 | Inference (temperature, top-k) | `src/slm/generator.py` · `Generator` | 03 |

## Results (Colab T4, 29 Nov 2026)

| Model | Parameters | Val loss | Perplexity | Bits per character |
|---|---|---|---|---|
| GPT from scratch (this repo) | 12.3M | 4.27 | 71.8 | 1.42 |
| SmolLM2-135M, no fine-tuning | 135M | 2.71 | 15.1 | 0.83 |
| SmolLM2-135M, fine-tuned (`finetune_smollm/`) | 135M | 2.47 | 11.9 | 0.76 |

The scratch model reached its best validation loss (4.29) at step 700, about 28 passes over the
training tokens; training loss kept falling to 0.83 by step 1,500 while validation loss rose to 4.88,
and early stopping ended the run. Perplexity is per token and the tokenizers differ, so bits per
character is the comparable column. Fine-tuning (3 epochs, 138 steps, under 2 minutes on a T4)
lowered SmolLM2's validation loss from 2.519 to 2.474 with no overfitting.

## Repository layout

```
src/slm/          the package (one class per pipeline stage)
notebooks/        01 data preparation · 02 training · 03 evaluation and generation (Colab)
tests/            CPU smoke test of the full pipeline
finetune_smollm/  side project: fine-tuning SmolLM2-135M on the same text (see its README)
design/           UML diagrams: PlantUML sources (*.puml) and rendered PNGs (png/)
results/          loss curve of the Colab training run
```

## Running on Google Colab

1. Upload the textbook PDF to Google Drive as `MyDrive/OOAD_SLM/book.pdf`.
2. Create a GitHub fine-grained personal access token with read access to this repository
   and add it in Colab → Secrets as `GITHUB_TOKEN`. Set `GITHUB_USER` in the first cell of each notebook.
3. Run `01_data_preparation` (CPU is enough), then `02_training` on a T4 GPU, then `03_evaluation_and_generation`.

Code comes from GitHub; the corpus, tokenizer, token files and checkpoints live only on Google Drive
(`MyDrive/OOAD_SLM/`). The textbook is copyrighted, so no book text or derived data is committed.
If a Colab runtime disconnects, re-running `02_training` resumes from `checkpoints/last.pt`.

## UML diagrams

| File | Diagram |
|---|---|
| `design/01_use_case.puml` | Use case diagram |
| `design/02_domain_class.puml` | Domain class model (analysis) |
| `design/03_design_class.puml` | Design class diagram (as implemented) |
| `design/04-06_seq_*.puml` | Sequence diagrams: data preparation, training, generation |
| `design/07_activity_pipeline.puml` | Activity diagram of the end-to-end workflow |
| `design/08_state_training_run.puml` | State diagram of a training run |
| `design/09_component.puml`, `10_deployment.puml` | Component and deployment diagrams |

Render with `java -jar plantuml.jar -tpng -o png design/*.puml`.

## Local smoke test

```
pip install -r requirements.txt torch
python tests/test_smoke.py <data_dir> <tokenizer.json>
```
