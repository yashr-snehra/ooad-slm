# OOAD SLM: a small language model trained from scratch on one textbook

A 12.3M-parameter GPT-style language model trained end to end on *Object-Oriented Modeling and Design with UML* (Blaha & Rumbaugh, 2nd ed.). Every stage of the pipeline is implemented from first principles in PyTorch: PDF text extraction, cleaning, a byte-level BPE tokenizer, dataset preparation, the transformer, the training loop, evaluation and text generation. The system itself is modelled and documented with object-oriented analysis and design (UML). A side project fine-tunes a pretrained SLM on the same text and compares the two approaches.

Built as an Object-Oriented Analysis and Design course project.

## Highlights

- **No training framework:** tokenizer, model, optimizer setup, learning-rate schedule, checkpointing and sampling are all written in this repo and explained in the docs.
- **Byte-level BPE tokenizer from scratch:** trains 3,839 merges on the book in about 5 seconds using incremental pair counting.
- **Robust training on free hardware:** fp16 mixed precision on a Colab T4, checkpoints on Google Drive, automatic resume after a disconnect, early stopping.
- **Honest evaluation:** validation loss, perplexity and bits per character (the only metric comparable across tokenizers); overfitting diagnosed and explained rather than hidden.
- **Full OOAD treatment:** requirements, use cases, domain and design class models, sequence, activity, state, component and deployment diagrams; the design class diagram is checked against the code.

## Results

| Model | Starting point | Parameters | Val loss | Perplexity | Bits per character |
|---|---|---|---|---|---|
| GPT from scratch (this repo) | Random weights | 12.3M | 4.27 | 71.8 | 1.42 |
| SmolLM2-135M, no fine-tuning | Pretrained on ~2T tokens | 135M | 2.71 | 15.1 | 0.83 |
| SmolLM2-135M, fine-tuned (`finetune_smollm/`) | The row above + 3 epochs on the book | 135M | 2.47 | 11.9 | 0.76 |

![Validation loss bottomed at step 700 while training loss kept falling](results/loss_curve.png)

- The scratch model's validation loss bottomed at **4.29 at step 700** (about 28 passes over 207k training tokens). Training loss kept falling to 0.83 while validation loss rose to 4.88: 12.3M parameters on one book overfit, as expected. Early stopping ended the run at step 1,500 after 10.8 minutes on a T4.
- Perplexity fell from 4,096 (random guessing) to **71.8**.
- The pretrained SmolLM2 beats the scratch model before seeing the book; fine-tuning cuts a further 9%, reaching **47% fewer bits per character** than the scratch model, with no overfitting (validation loss 2.519 → 2.477 → 2.474 over 3 epochs).

## Pipeline

```mermaid
flowchart LR
  A[Textbook PDF] --> B[PdfExtractor] --> C[TextCleaner] --> D[BPETokenizer] --> E[TokenDataset]
  E --> F[GPT] --> G[Trainer + Evaluator] --> H[best.pt] --> I[Generator]
```

| # | Stage | Code | Notebook |
|---|---|---|---|
| 1 | Data collection (PDF → text) | `src/slm/corpus.py` · `PdfExtractor` | 01 |
| 2 | Cleaning | `src/slm/corpus.py` · `TextCleaner` | 01 |
| 3 | Tokenization (BPE, vocab 4,096) | `src/slm/tokenizer.py` · `BPETokenizer` | 01 |
| 4 | Dataset preparation (train/val split) | `src/slm/dataset.py` · `TokenDataset` | 01 |
| 5 | Model (decoder-only transformer) | `src/slm/model.py` · `GPT` | 02 |
| 6 | Training (AdamW, warmup + cosine LR, checkpoints) | `src/slm/trainer.py` · `Trainer` | 02 |
| 7 | Evaluation (loss, perplexity, bits per character) | `src/slm/evaluator.py` · `Evaluator` | 03 |
| 8 | Inference (temperature, top-k) | `src/slm/generator.py` · `Generator` | 03 |

## Object-oriented analysis and design

| Use case diagram | Design class diagram (as implemented) |
|---|---|
| ![Use case diagram](design/png/use_case.png) | ![Design class diagram](design/png/design_class.png) |

All ten diagrams are PlantUML sources in [`design/`](design) with rendered PNGs in [`design/png/`](design/png): use case, domain class, design class, three sequence diagrams (data preparation, training, generation), activity, state (training-run lifecycle), component and deployment.

## Documentation

| Document | Contents |
|---|---|
| [Analysis and design document](docs/analysis-and-design.md) | Problem statement, SRS (13 functional, 9 non-functional requirements), use case model and descriptions, domain, state and interaction models, system design, class design, testing, results |
| [Training guide](docs/slm-training-guide.md) | Every stage of training a language model, explained with this project's code and numbers |
| [Build log](docs/build-log.md) | How the project was built, step by step |

## Repository layout

```
src/slm/          the package: one class per pipeline stage
notebooks/        01 data preparation · 02 training · 03 evaluation and generation (Colab)
finetune_smollm/  side project: fine-tuning SmolLM2-135M on the same text
design/           UML diagrams: PlantUML sources (*.puml) and rendered PNGs (png/)
docs/             analysis and design document, training guide, build log
results/          loss curve of the training run
tests/            CPU smoke test of the full pipeline
```

## Running it

The textbook is copyrighted and is **not** included. To reproduce the run you need your own copy of the PDF.

1. Upload the PDF to Google Drive as `MyDrive/OOAD_SLM/book.pdf`.
2. Open the notebooks in Colab and run them in order:
   - [01 · Data preparation](https://colab.research.google.com/github/yashr-snehra/ooad-slm/blob/main/notebooks/01_data_preparation.ipynb) (CPU is enough)
   - [02 · Training](https://colab.research.google.com/github/yashr-snehra/ooad-slm/blob/main/notebooks/02_training.ipynb) (T4 GPU)
   - [03 · Evaluation and generation](https://colab.research.google.com/github/yashr-snehra/ooad-slm/blob/main/notebooks/03_evaluation_and_generation.ipynb)
   - [Side project · Fine-tuning SmolLM2](https://colab.research.google.com/github/yashr-snehra/ooad-slm/blob/main/finetune_smollm/finetune_smollm2.ipynb) (T4 GPU)

Each notebook clones this repo, mounts Drive, and writes the corpus, tokenizer, token files, checkpoints and results to `MyDrive/OOAD_SLM/`. If a Colab runtime disconnects, re-running `02_training` resumes from `checkpoints/last.pt`.

Local smoke test (CPU, tiny model):

```
pip install -r requirements.txt torch
python tests/test_smoke.py <data_dir> <tokenizer.json>
```

Render the diagrams: `java -jar plantuml.jar -tpng -o png design/*.puml`

## Tech stack

Python · PyTorch · PyMuPDF · regex · NumPy · Matplotlib · Hugging Face transformers (side project) · Google Colab (T4) · Google Drive · PlantUML

## License

Code and documentation: [MIT](LICENSE). The textbook and any text derived from it are not part of this repository.
