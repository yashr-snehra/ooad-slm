# Side project: fine-tuning SmolLM2-135M on the textbook

Compares the two ways of getting a language model for one book:

| | Main project | This side project |
|---|---|---|
| Starting point | Random weights | SmolLM2-135M, pretrained on ~2T tokens |
| Training | Pretraining from scratch | Full fine-tuning, 3 epochs, lr 5e-5 |
| Tokenizer | Own BPE, 4,096 tokens | SmolLM2 tokenizer, 49,152 tokens |

Because the tokenizers differ, loss and perplexity are not comparable between the models.
`finetune_smollm2.ipynb` reports **bits per character** on the validation split, which is.

Run order on Colab (T4): `notebooks/01` → `02` → `03` (writes `results/scratch.json`) → this notebook.
Outputs go to `MyDrive/OOAD_SLM/finetune_smollm/` and `MyDrive/OOAD_SLM/results/`.
