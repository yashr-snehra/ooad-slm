# OOAD SLM — Analysis and Design Document

**Project:** A small language model trained from scratch on *Object-Oriented Modeling and Design with UML* (Blaha & Rumbaugh, 2nd ed.)
**Author:** Yashraj Singh Nehra · B.Tech CSE (AI & ML)
**Course:** Object-Oriented Analysis and Design

---

## 1 Introduction

### 1.1 Problem statement

The project trains a small language model (SLM) end to end on a single textbook, *Object-Oriented Modeling and Design with UML*, and demonstrates every stage of the training pipeline: data collection, cleaning, tokenization, dataset preparation, model construction, training, evaluation and inference. The system must run on free cloud hardware (Google Colab T4 GPU) and must be explainable line by line, so all core components are implemented from first principles rather than taken from a training framework.

### 1.2 Objectives

1. Convert a 501-page PDF into a clean training corpus.
2. Implement a byte-level BPE tokenizer and train it on the corpus.
3. Implement and train a decoder-only transformer (12.3M parameters) from random weights.
4. Measure the model with validation loss, perplexity and bits per character, and diagnose overfitting.
5. Generate text from the trained model with controllable sampling.
6. Compare pretraining from scratch with fine-tuning a pretrained SLM (SmolLM2-135M) on the same text.
7. Model and document the system with object-oriented analysis and design (UML).

### 1.3 Scope

| In scope | Out of scope |
| --- | --- |
| One source text (the textbook) | Multi-document or web-scale corpora |
| Pretraining a GPT-style model from scratch | Instruction tuning, RLHF, chat behaviour |
| Offline evaluation and text generation in notebooks | A deployed web service or API |
| Fine-tuning comparison with one pretrained model | Benchmarking across many pretrained models |
| UML models of the training system | Retrieval-augmented question answering |

### 1.4 Development process

The work follows the process described in the textbook itself (Blaha & Rumbaugh, Part 2): **system conception** (section 1) → **domain analysis** with class, state and interaction models (sections 3–6) → **application analysis** through use cases → **system design** (section 7) → **class design** (section 8) → **implementation and testing** (section 9).

### 1.5 Definitions

| Term | Meaning in this document |
| --- | --- |
| SLM | Small language model: a transformer language model with millions rather than billions of parameters |
| Token | Unit of text the model reads and predicts, produced by the BPE tokenizer |
| Corpus | The cleaned plain text extracted from the textbook (994k characters) |
| Checkpoint | Saved model, optimizer and training state (`best.pt`, `last.pt`) |
| Perplexity | e raised to the validation loss: the effective number of next-token choices |
| Bits per character (BPC) | Loss converted to bits per character of text; comparable across tokenizers |

## 2 Software requirements specification

### 2.1 Functional requirements

| ID | Requirement | Use case | Implemented by |
| --- | --- | --- | --- |
| FR-1 | Extract body text from the textbook PDF, excluding running headers, page numbers, figure labels, front matter and index | UC1 | `PdfExtractor` |
| FR-2 | Remove citation-only sections and normalise Unicode, quotes, dashes, hyphenation and spacing | UC1 | `TextCleaner` |
| FR-3 | Train a byte-level BPE tokenizer to a configurable vocabulary size (default 4,096) with an end-of-text special token | UC2 | `BPETokenizer.train` |
| FR-4 | Encode and decode any text losslessly; save and load the tokenizer | UC2 | `BPETokenizer` |
| FR-5 | Encode the corpus and split it into training and validation sets covering all chapters | UC3 | `prepare_splits` |
| FR-6 | Serve random training windows of `block_size` tokens with next-token targets | UC3, UC5 | `TokenDataset.get_batch` |
| FR-7 | Configure model and training hyper-parameters in one place and save them with each run | UC4 | `ModelConfig`, `TrainConfig` |
| FR-8 | Train a decoder-only transformer with AdamW, warmup + cosine learning-rate decay and gradient clipping | UC5 | `GPT`, `Trainer` |
| FR-9 | Save the best-validation and latest checkpoints, and resume a run from the latest | UC5 | `Trainer.save`, `Trainer.resume` |
| FR-10 | Stop training early when validation loss has not improved for a set number of evaluations | UC5 | `Trainer.train` |
| FR-11 | Report train/validation loss, perplexity and bits per character | UC6 | `Evaluator`, notebook 03 |
| FR-12 | Generate text from a prompt with temperature and top-k sampling | UC7 | `Generator` |
| FR-13 | Fine-tune a pretrained SLM on the same corpus and compare it with the scratch model | UC8, UC9 | `finetune_smollm2.ipynb` |

### 2.2 Non-functional requirements

| ID | Category | Requirement | How it is met |
| --- | --- | --- | --- |
| NFR-1 | Cost / hardware | Train on a free Colab T4 (16 GB) | 12.3M-parameter model; fp16 mixed precision; run finished in 10.8 minutes |
| NFR-2 | Reliability | No loss of training progress on a runtime disconnect | `last.pt` on Google Drive every 100 steps; automatic resume |
| NFR-3 | Reproducibility | Same configuration gives comparable runs | Fixed seed 1337; configs saved to `run_config.json`; fixed-seed evaluation batches |
| NFR-4 | Explainability | Every pipeline stage can be explained line by line | Tokenizer, model and training loop written from scratch; one class per stage |
| NFR-5 | Maintainability | Code is version-controlled and separate from notebooks | `src/slm` package in a GitHub repo; notebooks are thin callers |
| NFR-6 | Legal / copyright | The copyrighted book text is not redistributed | `.gitignore` excludes the PDF, corpus, token files and checkpoints; data lives only on the owner's Drive |
| NFR-7 | Security | Credentials are not stored in code | Optional GitHub token read from Colab Secrets at runtime |
| NFR-8 | Performance | Tokenizer training completes in seconds | Incremental pair counting over unique pieces: about 5 s for 3,839 merges |
| NFR-9 | Testability | The full pipeline can be checked without a GPU | CPU smoke test (`tests/test_smoke.py`) with a tiny model |

### 2.3 Constraints and assumptions

- **Data:** one textbook, about 229k tokens. This is far below what a model of this size normally sees, so overfitting is expected and is part of the analysis.
- **Hardware:** the developer laptop's Intel Arc GPU lacks CUDA support for this workflow, so all training runs on Colab.
- **Platform:** Python 3, PyTorch, PyMuPDF; Hugging Face `transformers` only in the fine-tuning side project.
- **Assumption:** the PDF has a selectable text layer (verified: no OCR needed).

## 3 Use case model

Ten use cases cover the system: nine for the ML developer and two for the course evaluator, who reviews results and can generate text. Colab, Google Drive and the Hugging Face Hub are secondary (system) actors.

![Use case diagram](../design/png/use_case.png)
*Figure 1. Use case diagram (`design/01_use_case.puml`).*

### 3.1 Actors

| Actor | Type | Goal |
| --- | --- | --- |
| ML Developer (student) | Primary | Build, train, evaluate and compare the language model |
| Course Evaluator | Primary | Review results and check that the model generates text |
| Google Colab | Secondary system | Provide the GPU runtime for training and fine-tuning |
| Google Drive | Secondary system | Store the PDF, corpus, tokenizer, token files, checkpoints and results |
| Hugging Face Hub | Secondary system | Supply the pretrained SmolLM2-135M weights |

### 3.2 Use case summary

| ID | Use case | Primary actor | Precondition | Postcondition |
| --- | --- | --- | --- | --- |
| UC1 | Prepare corpus | Developer | `book.pdf` on Drive | `corpus.txt` on Drive |
| UC2 | Train tokenizer | Developer | UC1 done | `tokenizer.json` on Drive |
| UC3 | Build dataset splits | Developer | UC2 done | `train.bin`, `val.bin`, `meta.json` on Drive |
| UC4 | Configure model | Developer | UC3 done | `run_config.json` saved |
| UC5 | Train model | Developer | UC4 done, T4 runtime | `best.pt`, `last.pt`, `history.json` |
| UC6 | Evaluate model | Developer | `best.pt` exists | Loss, perplexity, BPC reported; `results/scratch.json` |
| UC7 | Generate text | Developer, Evaluator | `best.pt` and tokenizer exist | Generated text shown |
| UC8 | Fine-tune pretrained model | Developer | UC1 done, T4 runtime | Fine-tuned model and `results/finetune.json` |
| UC9 | Compare models | Developer | UC6 and UC8 done | Comparison table by bits per character |
| UC10 | Review results | Evaluator | UC6 or UC9 done | Results accepted or questioned |

Include relationships: UC1 includes *Extract text from PDF* and *Clean text*; UC5 includes *Save checkpoint*; UC9 includes UC6. Extend relationships: *Resume training* extends UC5 when the runtime disconnected; *Stop early* extends UC5 when validation loss stops improving.

### 3.3 Use case descriptions

**UC1 Prepare corpus**

| Field | Description |
| --- | --- |
| Primary actor | ML Developer |
| Trigger | Developer runs notebook 01 |
| Main flow | 1. System mounts Google Drive and reads `book.pdf`. 2. System reads PDF pages 19–486 as text blocks with font data. 3. System drops blocks that are mostly Helvetica (headers, page numbers, figure labels) and short blocks without sentence punctuation. 4. System marks Bookman headings with `##`. 5. System drops Bibliographic Notes and References sections. 6. System normalises Unicode, quotes, dashes, hyphenation and spacing. 7. System writes `corpus.txt` and reports characters, words and lines. |
| Alternative flow | 1a. `book.pdf` missing: the notebook stops with a file-not-found error; the developer uploads the file and re-runs. |
| Result | 994k characters, 157k words |

**UC5 Train model**

| Field | Description |
| --- | --- |
| Primary actor | ML Developer |
| Secondary actors | Google Colab, Google Drive |
| Trigger | Developer runs notebook 02 on a T4 runtime |
| Main flow | 1. System builds the GPT from `ModelConfig` and the AdamW optimizer. 2. System checks Drive for `last.pt`. 3. Every 100 steps the system estimates train and validation loss, saves `best.pt` if validation improved, and always saves `last.pt` and `history.json`. 4. Each step: sample 32 windows of 256 tokens, forward pass, scaled backward pass, clip gradients to 1.0, optimizer step with the scheduled learning rate. 5. System plots the loss curves. |
| Extension: Resume training | 2a. `last.pt` exists: the system restores model, optimizer, scaler, step and history, then continues from step 3. |
| Extension: Stop early | 3a. Validation loss has not improved for 8 evaluations: the system stops and keeps `best.pt` from the best step. |
| Exception | Runtime disconnects mid-run: progress since the last checkpoint (at most 100 steps) is lost; the developer re-runs the notebook (extension 2a). |
| Result | Best validation loss 4.29 at step 700; early stop at step 1,500 after 10.8 minutes |

**UC7 Generate text**

| Field | Description |
| --- | --- |
| Primary actors | ML Developer, Course Evaluator |
| Trigger | User enters a prompt in notebook 03 |
| Main flow | 1. System encodes the prompt with the tokenizer. 2. For each new token: crop the context to 256 tokens, run the model, divide the last logits by the temperature, keep the top-k, sample one token and append it. 3. System decodes and shows the text. |
| Alternative flow | 2a. A fixed seed is given: sampling is repeatable. |
| Quality expectation | Text sounds like the textbook but is not reliably correct, because the model was trained on one book only. |

The remaining use cases follow the same pattern, with the flows given by the summary table and the sequence diagrams in section 6.

## 4 Domain class model

The domain model captures the problem-space concepts before any implementation choice: 18 classes in three groups, data (textbook to training example), model (language model, layers, checkpoints) and use (prompts and generated text). Classes were found by noun extraction from the problem statement and the use case descriptions, then pruned of redundant, vague and implementation-only candidates, following the textbook's chapter 12.

![Domain class model](../design/png/domain_class.png)
*Figure 2. Domain class model (`design/02_domain_class.puml`).*

### 4.1 Class dictionary

| Class | Description | Key attributes |
| --- | --- | --- |
| Textbook | The source PDF | title, authors, edition, pageCount |
| Page | One page of the textbook | number |
| TextBlock | A positioned run of text on a page, with its font | text, font, isHeading |
| Corpus | The cleaned training text | characters, words |
| Tokenizer | Maps text to token ids and back | vocabSize |
| Token | One vocabulary entry: an id and its byte sequence | id, bytes |
| MergeRule | One learned BPE merge, applied in rank order | rank, left, right |
| TokenSequence | The whole corpus as token ids | length |
| DataSplit | Training or validation portion of the token sequence | name, tokenCount |
| TrainingExample | A window of `blockSize` tokens and its shifted targets | blockSize |
| LanguageModel | A next-token predictor | parameterCount, contextLength |
| TransformerLayer | One attention + feed-forward block | heads, width |
| PretrainedModel | A language model already trained elsewhere (SmolLM2) | name, pretrainingTokens |
| TrainingRun | One execution of training with a fixed configuration | maxSteps, learningRate, status |
| Checkpoint | Saved state at a step | step, validationLoss, kind |
| Evaluation | Measured quality at a checkpoint | loss, perplexity, bitsPerCharacter |
| Prompt | Text given to the model to continue | text |
| GeneratedText | The model's continuation of a prompt | text, temperature, topK |

### 4.2 Key associations and multiplicities

- **Composition:** a Textbook has 1..\* Pages; a Page has 0..\* TextBlocks; a Tokenizer owns at least 256 Tokens (one per byte) and 0..\* MergeRules; a TokenSequence is composed of exactly 2 DataSplits; a LanguageModel has 1..\* TransformerLayers; a TrainingRun owns its Checkpoints and Evaluations.
- **Aggregation:** a Corpus is built from 1..\* cleaned TextBlocks, which exist independently on their pages.
- **Generalization:** PretrainedModel is a kind of LanguageModel; both are used the same way for generation and evaluation.
- **Association:** a TrainingRun optimises exactly one LanguageModel and uses both DataSplits; each Evaluation measures one Checkpoint; GeneratedText continues one Prompt and is produced by one LanguageModel.

## 5 State model

The TrainingRun is the only class with significant time-dependent behaviour, so it gets a state diagram. *Running* is a composite state whose sub-states (Stepping, Evaluating, Checkpointing) repeat every 100 steps; a run leaves it by disconnect, early stop or completion. The *Interrupted → Configured → Resuming* path is what makes the system tolerant of Colab disconnects (NFR-2).

![State diagram of a training run](../design/png/state_training_run.png)
*Figure 3. State diagram of a training run (`design/08_state_training_run.puml`).*

| State | Meaning | Entry / activity | Leaves on |
| --- | --- | --- | --- |
| Configured | `Trainer` built from the two configs | Create model, optimizer, datasets | `last.pt` found → Resuming; none → Running |
| Resuming | Restoring saved state | Load model, optimizer, scaler, step, history | State restored → Running |
| Running / Stepping | One optimisation step | Batch, forward, backward, clip, AdamW update | Step multiple of 100 → Evaluating |
| Running / Evaluating | Measuring progress | Mean loss over 50 fixed batches per split | Losses measured → Checkpointing |
| Running / Checkpointing | Persisting progress | Save `best.pt` if improved; always `last.pt` and `history.json` | `bad_evals` < 8 → Stepping |
| Interrupted | Colab runtime lost | None (process gone) | Notebook re-run → Configured |
| EarlyStopped | `bad_evals` ≥ patience (8) | Stop loop | `best.pt` evaluated → Evaluated |
| Completed | Step = `max_iters` (3,000) | Stop loop | `best.pt` evaluated → Evaluated |
| Evaluated | Final metrics recorded | Notebook 03 writes `results/scratch.json` | Final state |

The actual run went Configured → Running → EarlyStopped at step 1,500 (validation loss last improved at step 700) → Evaluated.

## 6 Interaction model

Three sequence diagrams show how objects collaborate in the three core use cases, and one activity diagram shows the whole workflow across notebooks, including the decisions that the sequence diagrams treat as fragments.

### 6.1 Prepare corpus, tokenizer and splits (UC1–UC3)

Notebook 01 drives two module functions. `build_corpus` delegates page reading to `PdfExtractor` and normalisation to `TextCleaner`; `prepare_splits` asks the `BPETokenizer` to encode the corpus and writes the binary splits. Every artefact goes to Google Drive, so later notebooks can run on a different runtime.

![Sequence diagram for data preparation](../design/png/seq_data_preparation.png)
*Figure 4. Sequence diagram for data preparation (`design/04_seq_data_preparation.puml`).*

### 6.2 Train model (UC5)

`Trainer` is the controller. The outer `loop` fragment is the step loop; the `alt` fragment on `step % eval_interval == 0` delegates measurement to `Evaluator`, and a nested `alt` decides whether to save `best.pt`. The `opt` fragment is the early-stop exit. Gradients flow back through `GPT` before `AdamW` applies the update.

![Sequence diagram for training](../design/png/seq_training.png)
*Figure 5. Sequence diagram for training (`design/05_seq_training.puml`).*

### 6.3 Generate text (UC7)

`Generator` coordinates the tokenizer and the model; the loop runs once per new token, which is why generation cost grows with output length.

![Sequence diagram for generation](../design/png/seq_generation.png)
*Figure 6. Sequence diagram for generation (`design/06_seq_generation.puml`).*

### 6.4 End-to-end workflow

The activity diagram uses one partition per notebook. It shows the resume decision, the evaluation decision inside the training loop, the loop's exit condition (`step < max_iters` and `bad_evals < patience`), and the fork after notebook 03, where reporting and the fine-tuning side project can proceed in parallel.

![Activity diagram of the end-to-end workflow](../design/png/activity_pipeline.png)
*Figure 7. Activity diagram of the end-to-end workflow (`design/07_activity_pipeline.puml`).*

## 7 System design

The system is a **batch pipeline**: each stage reads the previous stage's artefacts from storage and writes its own, so stages can run on different machines and at different times. Following the textbook's chapter 14, the design decisions below cover subsystem partitioning, hardware allocation, data storage, control, and boundary conditions.

### 7.1 Subsystems

| Subsystem | Modules | Responsibility | Input → output |
| --- | --- | --- | --- |
| Data preparation | `corpus`, `tokenizer`, `dataset` | Text extraction, cleaning, tokenization, splitting | `book.pdf` → `corpus.txt`, `tokenizer.json`, `train.bin`, `val.bin` |
| Modelling | `config`, `model` | Define and build the network | configs → `GPT` object |
| Training | `trainer`, `evaluator` | Optimise and checkpoint the model | `.bin` files → `best.pt`, `last.pt`, `history.json` |
| Inference | `generator` | Sample text | `best.pt` + tokenizer + prompt → text |
| Presentation | notebooks 01–03, side-project notebook | Orchestrate stages, plot and print results | user actions → calls into the package |

Dependencies point one way, from presentation down to data preparation; no package module imports a notebook, and `model` depends only on `config` and PyTorch.

![Component diagram](../design/png/component.png)
*Figure 8. Component diagram (`design/09_component.puml`).*

### 7.2 Hardware allocation and deployment

Training needs a CUDA GPU, which the developer laptop lacks, so computation is allocated to a Google Colab VM with a T4. Code travels through the GitHub repository; data and models travel through Google Drive, which outlives the Colab VM.

![Deployment diagram](../design/png/deployment.png)
*Figure 9. Deployment diagram (`design/10_deployment.puml`).*

### 7.3 Data storage

| Data | Format | Location | Reason |
| --- | --- | --- | --- |
| Source code | Python modules, notebooks | GitHub + local working copy | Version control; no book text |
| Corpus | UTF-8 text | Drive `data/corpus.txt` | Human-readable for inspection |
| Tokenizer | JSON (merges + special tokens) | Drive `tokenizer/` | Small, portable, reloadable |
| Token splits | Raw `uint16` arrays | Drive `data/*.bin` | Vocabulary < 65,536 fits in 2 bytes; fast slicing |
| Checkpoints | PyTorch `.pt` (state dicts + configs + history) | Drive `checkpoints/` | Resume after disconnect; reload for evaluation |
| Results | JSON | Drive `results/` | Machine-readable comparison across notebooks |

### 7.4 Control and boundary conditions

- **Control:** procedure-driven. Each notebook calls the package in a fixed order; `Trainer.train` owns the training loop.
- **Initialisation:** every notebook begins with the same setup cell (mount Drive, clone or pull the repo, install requirements).
- **Termination:** a run ends on `max_iters`, early stop, or runtime loss.
- **Failure:** a disconnect loses at most 100 steps; `resume()` restores model, optimizer, gradient scaler, step counter, best loss and history.

### 7.5 Design decisions

| Decision | Alternatives considered | Choice and reason |
| --- | --- | --- |
| Tokenizer | Character-level; pretrained GPT-2 BPE | Own byte-level BPE, vocab 4,096: demonstrates the step; vocab sized to 229k tokens; no unknown tokens |
| Model implementation | Hugging Face `transformers`; Karpathy's nanoGPT | Own PyTorch GPT: every line explainable (NFR-4) |
| Model size | 4M or 30M parameters | 12.3M (6 layers, 384 wide): trains in minutes on a T4; overfitting handled by dropout, weight decay, early stopping |
| Validation split | Last 10% of the text | Every 10th 2,048-token block: both splits cover all chapters |
| Precision | float32 | fp16 autocast + gradient scaler on T4: about twice as fast |
| Code delivery to Colab | Upload a zip each session | GitHub repo cloned in the notebook: versioned and clean |
| Comparison metric | Perplexity | Bits per character: independent of the tokenizer |

## 8 Class design

The design class diagram is drawn from the code as implemented in `src/slm`: every attribute, operation and default value in it exists in the source. Fourteen classes in eight modules, plus `torch.nn.Module` as the external base class of the four network classes.

![Design class diagram](../design/png/design_class.png)
*Figure 10. Design class diagram (`design/03_design_class.puml`).*

### 8.1 Class responsibilities

| Class | Responsibility | Collaborators |
| --- | --- | --- |
| `CorpusConfig` | Holds page range and cleaning rules | `PdfExtractor`, `TextCleaner` |
| `PdfExtractor` | Reads PDF blocks; keeps body text and headings | `CorpusConfig`, PyMuPDF |
| `TextCleaner` | Drops citation sections; normalises text | `CorpusConfig` |
| `BPETokenizer` | Trains merges; encodes, decodes, saves, loads | none (uses `regex`) |
| `TokenDataset` | Holds a token split; samples (input, target) batches | NumPy, PyTorch |
| `ModelConfig`, `TrainConfig` | Hold hyper-parameters | `GPT`, `Trainer` |
| `GPT` | Embeds tokens, runs the blocks, returns logits and loss; builds its optimizer | `Block`, `ModelConfig` |
| `Block` | One pre-norm transformer block with residual connections | `CausalSelfAttention`, `MLP` |
| `CausalSelfAttention` | Multi-head masked self-attention | PyTorch |
| `MLP` | Position-wise feed-forward network | PyTorch |
| `Trainer` | Runs the training loop, schedule, mixed precision, checkpoints, early stopping, resume | `GPT`, `TokenDataset`, `Evaluator`, configs |
| `Evaluator` | Mean loss over fixed-seed batches per split; perplexity | `GPT`, `TokenDataset` |
| `Generator` | Autoregressive sampling with temperature and top-k | `GPT`, `BPETokenizer` |

### 8.2 From analysis to design

| Domain class (section 4) | Design element |
| --- | --- |
| Textbook, Page, TextBlock | Not classes: a PyMuPDF document, its pages and block dictionaries, read inside `PdfExtractor` |
| Corpus | `corpus.txt`, produced by `build_corpus` |
| Tokenizer, Token, MergeRule | `BPETokenizer` with `vocab` (id → bytes) and `merges` ((a, b) → new id; insertion order = rank) |
| TokenSequence, DataSplit | `train.bin` / `val.bin`, written by `prepare_splits` |
| TrainingExample | An (x, y) tensor pair from `TokenDataset.get_batch` |
| LanguageModel, TransformerLayer | `GPT`, `Block` (+ `CausalSelfAttention`, `MLP`) |
| PretrainedModel | Hugging Face `LlamaForCausalLM` (SmolLM2) in the side project |
| TrainingRun | `Trainer` with its `step`, `best_val`, `bad_evals`, `history` |
| Checkpoint | `best.pt` / `last.pt` dictionaries written by `Trainer.save` |
| Evaluation | `Evaluator.estimate_loss` results; `history` records; `results/*.json` |
| Prompt, GeneratedText | Plain strings in and out of `Generator.generate` |

Several domain classes became data files or plain values rather than classes: they have no behaviour of their own, and modelling them as objects would add code without adding meaning.

### 8.3 Object-oriented principles applied

- **Single responsibility:** one class per pipeline stage; the notebooks only orchestrate.
- **Encapsulation:** internals such as `_merge`, `_encode_piece`, `_keep_block` and `_cache` are private; callers use `encode`, `decode`, `blocks`, `clean`.
- **Composition over inheritance:** `GPT` is composed of `Block`s, each composed of `CausalSelfAttention` and `MLP`; `Trainer` owns its model, datasets and evaluator.
- **Inheritance and polymorphism:** the four network classes inherit from `torch.nn.Module` and override `forward`; PyTorch calls them uniformly through `module(x)`.
- **Configuration objects:** dataclasses separate parameters from behaviour, so a run is fully described by two objects saved as JSON.
- **Class and static methods:** `BPETokenizer.load` is a factory classmethod; `TextCleaner.normalise` and `Evaluator.perplexity` are static because they need no instance state.
- **Facade functions:** `build_corpus`, `prepare_splits` and `load_model` give notebooks one call per stage.

## 9 Implementation and testing

### 9.1 Technology

| Layer | Technology |
| --- | --- |
| Language | Python 3 |
| Deep learning | PyTorch (scaled dot-product attention, AdamW, autocast, GradScaler) |
| PDF reading | PyMuPDF |
| Tokenizer pre-splitting | `regex` (Unicode classes for the GPT-2 split pattern) |
| Side project | Hugging Face `transformers` and `datasets` |
| Runtime | Google Colab, NVIDIA T4 16 GB |
| Storage / versioning | Google Drive; Git with GitHub |
| Diagrams | PlantUML (sources in `design/`) |

### 9.2 Repository structure

| Path | Contents |
| --- | --- |
| `src/slm/` | The package: `corpus`, `tokenizer`, `dataset`, `config`, `model`, `trainer`, `evaluator`, `generator` |
| `notebooks/` | `01_data_preparation`, `02_training`, `03_evaluation_and_generation` |
| `finetune_smollm/` | Side-project notebook and README |
| `tests/test_smoke.py` | CPU test of the full pipeline |
| `design/` | PlantUML sources and rendered PNGs of all ten diagrams |
| `docs/` | This document, the training guide and the build log |

### 9.3 Test cases

| ID | Test | Expected | Result |
| --- | --- | --- | --- |
| TC-1 | Encode then decode a sentence with a special token | Identical string | Pass |
| TC-2 | Build corpus from the PDF | No headers, page numbers or figure labels; ligatures fixed | Pass: 994,093 characters |
| TC-3 | Train tokenizer to 4,096 | 3,839 merges + 1 special token; domain words as single tokens | Pass in about 5 s |
| TC-4 | Loss at step 0 | About ln 4096 = 8.32 | Pass: 8.32 (smoke test), 8.36 (Colab) |
| TC-5 | 40 training steps on a tiny model (CPU) | Training loss decreases | Pass: 8.32 → 7.65 |
| TC-6 | Resume from `last.pt` | Step counter and history restored; no duplicate evaluation | Pass, after a fix to skip re-evaluating the resumed step |
| TC-7 | Load `best.pt` and generate | Text of the requested length | Pass |
| TC-8 | Execute every notebook cell with a tiny configuration | No errors | Pass (Colab setup cell replaced by local paths) |
| TC-9 | Run the fine-tuning notebook with a tiny stand-in Llama model | No errors | Pass, after replacing `warmup_ratio`, removed in transformers v5 |
| TC-10 | Full run of all notebooks on Colab T4 | Checkpoints and results written to Drive | Pass |

Tests TC-1 to TC-9 ran in a CPU environment before any Colab run, so the GPU sessions were spent on training rather than on debugging.

## 10 Results and conclusion

### 10.1 Results

The scratch model learned the textbook's language up to step 700 and then began to memorise it. Its best checkpoint reaches a validation perplexity of 71.8, against 4,096 for random guessing. Even before fine-tuning, the pretrained SmolLM2-135M beats it (0.83 against 1.42 bits per character); fine-tuning on the book cuts a further 9%, to 0.76, which is 47% fewer bits per character than the scratch model.

![Training and validation loss](../results/loss_curve.png)
*Figure 11. Training and validation loss of the scratch model (Colab T4).*

| Model | Starting point | Parameters | Val loss | Perplexity | Bits per character |
| --- | --- | --- | --- | --- | --- |
| GPT from scratch (this project) | Random weights | 12.3M | 4.27 | 71.8 | 1.42 |
| SmolLM2-135M, no fine-tuning | Pretrained on about 2 trillion tokens | 135M | 2.71 | 15.1 | 0.83 |
| SmolLM2-135M, fine-tuned | The row above + 3 epochs on the textbook | 135M | 2.47 | 11.9 | 0.76 |

Training loss fell from 8.36 to 0.83 over 1,500 steps, while validation loss reached its minimum of 4.29 at step 700 (about 28 passes over the 207k training tokens) and rose to 4.88 by step 1,500. Early stopping ended the run after 8 evaluations without improvement; the run took 10.8 minutes. Loss and perplexity are per token and the models use different tokenizers, so bits per character is the fair comparison.

Fine-tuning ran for 3 epochs (138 steps, 1 min 54 s on the T4). Validation loss fell 2.519 → 2.477 → 2.474 while training loss fell 2.585 → 2.372 → 2.296, so the pretrained model adapted without the overfitting the scratch model showed. In samples, the fine-tuned model adopts the textbook's vocabulary and even its section-heading style, while the base model drifts to unrelated web text, such as aggregation in data mining.

### 10.2 Conclusion

All eight stages of training a language model were implemented, tested and run end to end: extraction, cleaning, tokenization, dataset preparation, model, training, evaluation and generation. The results behave as theory predicts for 12.3M parameters trained on 207k tokens: rapid learning, then overfitting, controlled by keeping the best-validation checkpoint. The side project confirms the practical lesson that a pretrained model adapted to a small corpus far outperforms a model trained on that corpus alone.

### 10.3 Limitations

- One book is far too little data for a model to learn English and the subject from scratch; generated text is fluent in style but not reliable in content.
- Figure content (the UML diagrams in the book) is lost in text extraction.
- Evaluation is intrinsic (loss, perplexity, BPC); there is no task-level evaluation such as question answering accuracy.

### 10.4 Future work

- Expand the training data with synthetic question-answer pairs generated from each chapter.
- Instruction-tune the fine-tuned model so it answers OOAD questions directly.
- Add a task-level test set (for example, end-of-chapter exercises with reference answers).

### 10.5 References

1. M. Blaha, J. Rumbaugh. *Object-Oriented Modeling and Design with UML*, 2nd ed. Pearson Prentice Hall, 2005.
2. A. Vaswani et al. Attention Is All You Need. *NeurIPS*, 2017.
3. A. Radford et al. Language Models are Unsupervised Multitask Learners (GPT-2). OpenAI, 2019.
4. R. Sennrich, B. Haddow, A. Birch. Neural Machine Translation of Rare Words with Subword Units (BPE). *ACL*, 2016.
5. I. Loshchilov, F. Hutter. Decoupled Weight Decay Regularization (AdamW). *ICLR*, 2019.
6. A. Karpathy. nanoGPT (reference design for compact GPT training code). github.com/karpathy/nanoGPT.
7. L. Ben Allal et al. SmolLM2: When Smol Goes Big. Hugging Face, 2025.
