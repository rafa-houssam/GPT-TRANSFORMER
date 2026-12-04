# GPT-Transformer: Building a Language Model from Scratch

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)](https://jupyter.org/)

An educational, character-level language-model project implemented with PyTorch. It starts with the core ideas behind GPT-style next-token prediction and demonstrates how a small model learns to generate Shakespeare-style text.

> **Current implementation:** the notebook currently implements a character-level **bigram language model**. A complete Transformer is the natural next stage in the project, and a learning roadmap is included below.

---

## Project Overview

This repository shows the foundations of autoregressive text generation:

1. Load a raw text corpus.
2. Build a character vocabulary.
3. Convert text to integer token IDs.
4. Split sequences into training and validation targets.
5. Train a neural language model with cross-entropy loss.
6. Generate text from a seed token.

The model learns by predicting the next character from a previous context. It is intentionally small and simple so that every step of the pipeline remains easy to inspect.

---

## Repository Structure

```text
GPT-TRANSFORMER/
|-- train.ipynb    # Main training and experiment notebook
|-- input.txt      # Character-level training corpus
`-- README.md      # Project documentation
```

---

## Dataset

The project uses `input.txt`, a text corpus containing approximately:

| Property | Value |
|---|---:|
| Characters | 1,115,394 |
| Lines | 40,001 |
| Vocabulary size | 65 characters |
| Training split | 90% |
| Validation split | 10% |

The 65-character vocabulary includes lowercase and uppercase letters, whitespace, punctuation, and newlines.

For example, text is encoded character by character:

```text
"hii there" -> [46, 47, 47, 1, 58, 46, 43, 56, 43]
```

The notebook provides reversible `encode()` and `decode()` functions, so generated token IDs can be converted back into readable text.

---

## Current Model

The current `BigramLanguageModel` uses a learnable PyTorch embedding table:

```python
class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.token_embedding_table(idx)

        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(
                logits.view(B * T, C),
                targets.view(B * T)
            )
            return logits, loss

        return logits, None
```

Each character has a directly learnable mapping to the logits for every possible next character. The model therefore represents a **bigram probability table**; it does not yet use positional embeddings, self-attention, or Transformer blocks.

---

## Training Configuration

The saved notebook uses the following settings:

| Parameter | Value |
|---|---:|
| Context length | 8 characters |
| Final training batch size | 32 |
| Training steps | 10,000 |
| Optimizer | AdamW |
| Learning rate | `1e-3` |
| Loss function | Cross-entropy |
| Random seed | 1337 |

The context is split into input and target sequences such that each character predicts the next character:

```text
input:  "H"
target: "e"

input:  "He"
target: "l"

input:  "Hel"
target: "l"
```

The training split is sampled randomly rather than read in strictly ordered chunks.

---

## Results

After 10,000 optimization steps, the notebook reports a final training loss of approximately:

```text
2.382369041442871
```

The model also generates character sequences after training. An example saved by the notebook begins with text such as:

```text
lso br. ave aviasurf my, yxMPZI ivee iuedrd whar ksth y h bora s be hese
RIfans picspeserer hee tha,
TOFonk? me ain ckntoty ded...
```

Results will vary with PyTorch version and hardware behavior, but with the notebook's seed they should follow the same general trend. Generated text remains primitive because the current model only uses a one-character context.

---

## Getting Started

### Prerequisites

- Python 3.10 or newer
- Jupyter Notebook or JupyterLab
- PyTorch
- NumPy, installed as a dependency of PyTorch

### Installation

Clone the repository:

```bash
git clone https://github.com/rafa-houssam/GPT-TRANSFORMER.git
cd GPT-TRANSFORMER
```

Create and activate a virtual environment.

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch jupyter
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch jupyter
```

Launch Jupyter:

```bash
jupyter notebook
```

Open `train.ipynb`, ensure the project folder is the working directory, and run the cells from top to bottom.

> `input.txt` must remain in the same directory as `train.ipynb` because the notebook opens it with a relative path.

---

## Generating Text

After training, the notebook creates text by sampling repeatedly from the model:

```python
context = torch.zeros((1, 1), dtype=torch.long)
generated = m.generate(
    idx=context,
    max_new_tokens=500
)

print(decode(generated[0].tolist()))
```

The initial zero ID represents the first character in the vocabulary. The sampling loop:

1. Reads the current context.
2. Produces logits for the next character.
3. Converts logits into probabilities with softmax.
4. Samples one character with `torch.multinomial`.
5. Appends the character to the context.

---

## Transformer Learning Roadmap

This repository is structured as a foundation for a from-scratch Transformer:

- [ ] Replace the bigram embedding with token embeddings plus learned positional embeddings.
- [ ] Implement scaled dot-product attention.
- [ ] Add multi-head attention.
- [ ] Implement causal self-attention masking.
- [ ] Add a feed-forward network.
- [ ] Add residual connections and layer normalization.
- [ ] Assemble a Transformer block.
- [ ] Stack multiple Transformer blocks.
- [ ] Improve training and validation logging.
- [ ] Add checkpoint saving and resuming.
- [ ] Add configurable model and training arguments.
- [ ] Add text generation controls such as temperature and top-k sampling.
- [ ] Add evaluation metrics and loss visualization.

The key model shape is:

```text
Character IDs
  -> Token Embeddings
  -> Positional Embeddings
  -> Transformer Blocks
  -> Linear Output Head
  -> Vocabulary Probabilities
```

---

## Reproducibility Notes

- `torch.manual_seed(1337)` makes the notebook's setup reproducible.
- GPU acceleration is optional for this model.
- A CPU-only environment can run the notebook, although training may take longer.
- Batch sampling and output generation may differ slightly across environments.
- Train/validation boundaries are currently fixed to 90%/10%.

---

## Troubleshooting

### `FileNotFoundError: input.txt`

Open Jupyter at the repository root or update the path in the first notebook cell.

### `ModuleNotFoundError: No module named 'torch'`

Activate the virtual environment and install PyTorch:

```bash
python -m pip install torch
```

### CUDA is unavailable

The notebook defaults to tensors on the CPU, so it does not require a CUDA-enabled GPU.

### Training is slow

Reduce `steps`, `batch_size`, or `block_size` while experimenting. For the original 10,000-step training run, restore the values shown in the notebook.

---

## Further Reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Andrej Karpathy: Let's Build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY)
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)

---

## Contributing

Contributions are welcome. Useful additions include a full Transformer implementation, argument-based configuration, model checkpoints, validation sampling, unit tests, and quality-of-life improvements for notebook execution.

Before submitting a change:

1. Create a focused feature branch.
2. Keep experimental additions clearly separated from baseline implementations.
3. Document new hyperparameters and output behavior.
4. Verify the notebook runs from start to finish.

---

## License

No license has been specified yet. A license should be added before the project is considered reusable or redistributed.

---

## Author

Created by **Rafa Houssam**.

- GitHub: [@rafa-houssam](https://github.com/rafa-houssam)
- Repository: [rafa-houssam/GPT-TRANSFORMER](https://github.com/rafa-houssam/GPT-TRANSFORMER)
