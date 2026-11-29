# Training a Small Language Model — Study Guide

A walkthrough of every stage of training a language model, tied to the code and the numbers from this project.

## The big picture

A language model is a function that reads a sequence of tokens and outputs a probability for every possible next token. Training means adjusting its parameters so the true next token gets high probability across a large body of text. Generation is that prediction applied over and over, one token at a time.

A **small language model (SLM)** is the same architecture as GPT-style LLMs, scaled down: millions of parameters instead of billions. This one has 12.3M parameters and learns from one textbook of 229k tokens.

Every language model, large or small, goes through the same eight stages. Stages 1–4 turn raw text into numbers, stage 5 defines the network, stage 6 is where learning happens, and stages 7–8 measure and use the result.

```mermaid
flowchart LR
  subgraph A["Text becomes numbers (notebook 01)"]
    C1["1 Collect<br/>PDF to text blocks"] --> C2["2 Clean<br/>994k characters"] --> C3["3 Tokenize<br/>BPE, 4,096 tokens"] --> C4["4 Prepare<br/>207k / 23k split"]
  end
  subgraph B["The model learns and is used (notebooks 02 and 03)"]
    C5["5 Model<br/>GPT, 12.3M params"] --> C6["6 Train<br/>next-token loss"] --> C7["7 Evaluate<br/>loss, perplexity"] --> C8["8 Generate<br/>temperature, top-k"]
  end
  C4 --> C5
```

Stage 6 is the only stage where the model's parameters change; every other stage prepares for it or uses its result.

| Stage | Input | Output | Class |
| --- | --- | --- | --- |
| 1 Collect | Textbook PDF | Raw text blocks | `PdfExtractor` |
| 2 Clean | Raw blocks | `corpus.txt` (994k characters) | `TextCleaner` |
| 3 Tokenize | Corpus | Vocabulary of 4,096 tokens | `BPETokenizer` |
| 4 Prepare | Corpus + tokenizer | `train.bin`, `val.bin` (207k / 23k tokens) | `TokenDataset` |
| 5 Model | Config | 12.3M-parameter transformer | `GPT` |
| 6 Train | Batches of tokens | `best.pt` checkpoint | `Trainer` |
| 7 Evaluate | Checkpoint + validation data | Loss, perplexity | `Evaluator` |
| 8 Generate | Prompt | New text | `Generator` |

**What to expect from the result.** 207k training tokens is far too little for a model to learn English and the subject from scratch (models like this are usually trained on billions of tokens). The model learns the book's vocabulary and phrasing, produces text that sounds like the book, and overfits: training loss keeps falling while validation loss turns upward. Recognising and explaining this is part of understanding training, not a failure of the project.

## Detailed study, stage by stage

### 1. Data collection

A model can only learn what is in its training text, so the source decides the ceiling. The source here is one PDF. PDFs store positioned glyphs, not paragraphs, so extraction is lossy: diagrams become scattered labels and pages carry headers and page numbers.

`PdfExtractor` reads each page as text *blocks* with font information (PyMuPDF). Inspection showed body text set in Times while headers, page numbers and UML figure labels are set in Helvetica, so any block that is mostly Helvetica is dropped. Short blocks with no sentence punctuation are also dropped as stray figure labels. Headings (Bookman font) are kept and marked with `##`.

### 2. Cleaning

Noise in training text becomes noise in the output: the model spends capacity learning page numbers and broken words. `TextCleaner` removes citation-only sections (Bibliographic Notes, References), normalises Unicode (the ligature "ﬁ" becomes "fi"), converts curly quotes and dashes to ASCII, joins words hyphenated across lines ("Addi- son" → "Addison") and removes stray spaces. Result: 994k characters, 157k words.

### 3. Tokenization

Neural networks work on numbers, so text is split into **tokens** and each token gets an id. The choice is a trade-off:

- Characters: tiny vocabulary, but sequences are long and every word must be assembled letter by letter.
- Whole words: short sequences, but a huge vocabulary and no way to handle unseen words.
- **Subwords (BPE)**: frequent words become one token, rare words split into pieces. This is what GPT models use, and what this project uses.

**Byte Pair Encoding (BPE)**, as implemented in `BPETokenizer.train`:

1. Split text into word-like pieces with a regex (so " class" and "class" are separate pieces and merges never cross words).
2. Represent each piece as its UTF-8 bytes: ids 0–255. Any text can be encoded, so there is no unknown token.
3. Count every adjacent pair of ids in the corpus; merge the most frequent pair into a new id.
4. Repeat until the vocabulary reaches the target size: 256 bytes + 3,839 merges + 1 special token `<|endoftext|>` = 4,096.

Encoding applies the merges in the order they were learned. The tokenizer turns the book into 229,214 tokens, 4.34 characters per token; frequent domain words such as " aggregation", " encapsulation" and " association" become single tokens. Vocab size is matched to data size: a bigger vocabulary means many rare tokens seen only a few times, which the model cannot learn.

### 4. Dataset preparation

The token ids are saved as `uint16` arrays (`train.bin`, `val.bin`) so batches can be sliced quickly. A **validation set** is text the model never trains on; it measures whether the model learned general patterns or memorised the training text. Every 10th block of 2,048 tokens goes to validation, giving 206,686 train and 22,528 validation tokens. A plain "last 10%" split would put only the appendix and answers in validation, which reads differently from the chapters.

A training example is a random window of 256 tokens (`block_size`). The target is the same window shifted by one token, so one window gives 256 next-token predictions at once.

### 5. The model: a decoder-only transformer

`GPT` in `model.py`, configured by `ModelConfig`:

| Part | What it does | Setting |
| --- | --- | --- |
| Token embedding | Maps each id to a learned vector | 4,096 × 384 |
| Position embedding | Adds a learned vector per position, since attention itself ignores order | 256 × 384 |
| Transformer block × n_layer | Attention then MLP, each with LayerNorm before it and a residual connection around it | 6 blocks |
| Causal self-attention | Each token gathers information from earlier tokens | 6 heads × 64 dims |
| MLP | Per-token feed-forward network: 384 → 1,536 → 384 with GELU | |
| Final LayerNorm + head | Turns the last vector into a score (logit) per vocabulary token | Head shares weights with the token embedding |

**Attention.** For each token the model computes a query (what it is looking for), a key (what it offers) and a value (what it passes on). Scores between a query and all keys decide how much of each value to mix in:

$$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^{\top}}{\sqrt{d_k}}+M\right)V$$

The mask M is −∞ above the diagonal, so a token cannot see the future: that is what makes the model *causal* and able to generate left to right. Several heads run in parallel so different heads can track different relationships.

**Other details.** Residual connections (x + f(x)) let gradients flow through deep stacks. LayerNorm keeps activations at a stable scale. Dropout (20%) randomly zeroes activations during training to reduce overfitting. Weight tying reuses the embedding matrix as the output head, saving 1.6M parameters. Total: 12.29M parameters.

### 6. Training

The objective is **next-token prediction**, scored with cross-entropy: the negative log of the probability the model gave to the true next token, averaged over all positions.

$$\mathcal{L}=-\frac{1}{N}\sum_{t=1}^{N}\log p_\theta(x_{t+1}\mid x_{1..t})$$

An untrained model guesses uniformly over 4,096 tokens, so the starting loss should be ln 4096 = 8.32. The smoke test starts at 8.32, which confirms the setup is correct.

One training step in `Trainer.train`:

1. Sample 32 random windows of 256 tokens (8,192 predictions).
2. Forward pass: compute logits and loss.
3. Backward pass: backpropagation computes the gradient of the loss for every parameter.
4. Clip the total gradient norm to 1.0, which prevents rare huge updates.
5. AdamW update: Adam adapts the step size per parameter; the "W" applies weight decay (0.1) to matrices only, pulling weights toward zero to regularise.

**Learning-rate schedule.** 100 warmup steps raise the rate linearly to 6×10⁻⁴ (large early updates on random weights are unstable), then cosine decay lowers it to 6×10⁻⁵ by step 3,000 for fine adjustments at the end.

**Mixed precision.** On the T4 the forward pass runs in float16, about twice as fast. A GradScaler multiplies the loss before backpropagation so small gradients do not round to zero in float16.

**Checkpoints and early stopping.** Every 100 steps the trainer measures train and validation loss, saves `last.pt` (to resume after a Colab disconnect) and saves `best.pt` when validation loss improves. Training stops early after 8 evaluations without improvement.

**Epochs.** Each step sees 8,192 tokens, so one pass over the 207k training tokens takes about 25 steps; 3,000 steps would be about 120 passes. This is why overfitting arrives early.

### 7. Evaluation

**Validation loss** is the same cross-entropy measured on held-out text. **Perplexity** = e^loss is easier to read: the number of tokens the model is effectively choosing between at each step. Uniform guessing gives 4,096; lower is better.

Loss and perplexity are measured per token, so they change with the tokenizer: a model with bigger tokens has fewer, harder predictions. To compare with the fine-tuned SmolLM2 (different tokenizer), notebook 03 also reports **bits per character** = loss ÷ characters per token ÷ ln 2, the average information needed per character of text.

The key diagnostic is the gap between train and validation loss:

- Both falling together: the model is learning patterns that generalise.
- Train falling, validation flat or rising: **overfitting**, the model is memorising training text.

With 12.3M parameters and 207k tokens (about 60 parameters per training token), overfitting is guaranteed. Large models are trained with roughly 20 tokens *per parameter*. It is controlled with dropout, weight decay and keeping the best-validation checkpoint.

### 8. Generation (inference)

The model generates one token at a time: feed the prompt, take the logits at the last position, pick a token, append it, repeat (`Generator.generate`). Only the last 256 tokens fit in the context window, so longer text is cropped.

How the token is picked controls the output:

- **Temperature** divides the logits before softmax. Below 1 makes the distribution sharper (safe, repetitive); above 1 flattens it (varied, noisier).
- **Top-k** keeps only the k most likely tokens and discards the long tail of unlikely ones that produce gibberish.
- **Greedy decoding** (always the top token) tends to loop, so sampling is used.

### Pretraining vs. fine-tuning (side project)

The main project is **pretraining from scratch**: random weights, learning language and subject together from 229k tokens. **Fine-tuning** starts from a model already pretrained on trillions of tokens (SmolLM2-135M) and continues training on the book, so it only has to adapt, not learn English. The side project shows the difference in loss and output quality on the same data.

## Results from the training run

The model learned the book's text up to step 700, then started memorising it. The best checkpoint reaches a validation perplexity of 71.8, down from 4,096 for random guessing.

![Validation loss bottomed at step 700 while training loss kept falling](../results/loss_curve.png)

Up to step 700 both curves fall, so the model is learning patterns that carry over to unseen text. After that, training loss keeps dropping (2.79 → 0.83) while validation loss rises (4.29 → 4.88): the model is memorising passages rather than generalising. Step 700 is about 28 passes over the 207k training tokens. Early stopping ended the run after 8 evaluations without improvement; the 1,500 steps took 10.8 minutes on the T4.

| Model | Starting point | Parameters | Val loss | Perplexity | Bits per character |
| --- | --- | --- | --- | --- | --- |
| GPT from scratch | Random weights | 12.3M | 4.27 | 71.8 | 1.42 |
| SmolLM2-135M, no fine-tuning | Pretrained on about 2 trillion tokens | 135M | 2.71 | 15.1 | 0.83 |
| SmolLM2-135M, fine-tuned | The row above + 3 epochs on the book | 135M | 2.47 | 11.9 | 0.76 |

Loss and perplexity are per token and the models use different tokenizers, so only bits per character compares them fairly. The pretrained SmolLM2 already beats the scratch model before seeing the book (0.83 against 1.42 bits per character), because general English carries much of this text. Fine-tuning cuts a further 9%, to 0.76: 47% fewer bits per character than the scratch model. Its validation loss fell every epoch (2.519 → 2.477 → 2.474), with no overfitting.

## Glossary

| Term | Meaning |
| --- | --- |
| Token | The unit of text the model reads and predicts; here a byte sequence from BPE |
| Vocabulary | The set of all token ids (4,096) |
| Context window / block size | Maximum tokens the model sees at once (256) |
| Embedding | A learned vector representing a token or a position |
| Logits | Raw scores per vocabulary token before softmax |
| Softmax | Turns logits into probabilities that sum to 1 |
| Cross-entropy loss | −log of the probability given to the correct next token |
| Perplexity | e^loss; effective number of choices per step |
| Gradient | Direction and size of change for each parameter that reduces the loss |
| Backpropagation | Chain-rule algorithm that computes all gradients in one backward pass |
| Optimizer (AdamW) | Rule that turns gradients into parameter updates |
| Learning rate | Step size of each update |
| Batch | Group of examples processed together in one step |
| Epoch | One full pass over the training data |
| Overfitting | Memorising training data so validation performance gets worse |
| Regularisation | Dropout, weight decay, early stopping: techniques that limit overfitting |
| Checkpoint | Saved model and optimizer state |
| Pretraining | Training from random weights on raw text |
| Fine-tuning | Continuing training of a pretrained model on new data |

## Common questions

1. **Why not train on characters or whole words?** Characters make sequences 4× longer and force spelling to be learned; whole words give a huge vocabulary and cannot handle unseen words. BPE subwords sit in between.
2. **Why vocab 4,096 and not 50,000?** With 229k tokens, most of 50k tokens would appear only a handful of times and never be learned. Vocab should scale with data.
3. **Why is the starting loss 8.32?** It is ln(4096): a random model gives every token equal probability.
4. **What does the causal mask do?** It stops a position from attending to later positions, so training matches generation, where the future is unknown.
5. **Why divide by √d_k in attention?** Dot products grow with dimension; without scaling, softmax saturates and gradients vanish.
6. **Why does the model overfit?** 12.3M parameters vs. 207k training tokens; about 120 passes over the data at 3,000 steps. Remedies used: dropout 0.2, weight decay 0.1, best-validation checkpoint, early stopping.
7. **Why warmup?** Early gradients on random weights are large and noisy; a small initial learning rate prevents divergence.
8. **What is perplexity in plain words?** How many tokens the model is "torn between" on average at each step.
9. **Why a separate validation split, and why interleaved?** To measure generalisation on unseen text; interleaving keeps both splits representative of every chapter.
10. **Why weight tying?** Input and output embeddings represent the same tokens; sharing them saves 1.6M parameters and usually helps small models.
11. **What does temperature change?** The sharpness of the output distribution: low is deterministic and repetitive, high is diverse and noisy.
12. **How would you make it answer questions well?** More data (or synthetic Q&A data), or start from a pretrained model and fine-tune: see the side project.
