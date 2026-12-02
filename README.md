# Moyang Wang's LLM from Scratch

A small decoder-only language model built from scratch in PyTorch: byte-level BPE
tokenizer, Transformer (RoPE, Pre-RMSNorm, SwiGLU), cross-entropy, AdamW, cosine
learning-rate schedule, gradient clipping, checkpointing, and top-k / top-p sampling,
all written by hand instead of using PyTorch's built-in layers and optimizers
(no `nn.Linear`, `nn.Embedding`, or `torch.optim.AdamW`). Pretrained on TinyStories.

[Open the training notebook in Colab](https://colab.research.google.com/github/mwang693-rgb/llm-from-scratch/blob/main/notebooks/colab_train.ipynb)

Default model: 22,696,448 parameters, 4 layers, 16 heads, d_model 512, d_ff 1344,
context length 256, vocabulary size 10,000. Input embeddings and the output head
use separate weights. The 10K byte-level BPE tokenizer is in `vocab.pkl` and `merges.pkl`.

## Results: TinyStories pretraining

Full run on Colab GPU (Nov 17, 2026): 20,000 steps, batch size 64, context 256
(327.68M tokens), peak learning rate 3e-4 with cosine decay, about 70 minutes.

| | Step 200 | Step 20,000 (final) |
|---|---|---|
| Training loss | 5.26 | 1.48 |
| Validation loss | 5.22 | **1.47** |

![Training and validation loss](results/tinystories_lr3e-4/loss.png)

Files in [`results/tinystories_lr3e-4/`](results/tinystories_lr3e-4/): `metrics.jsonl`
(logged every 200 steps), `config.json`, `loss.png`, and a sample in `generation.txt`.
The checkpoint (~270 MB) is not included.

## Run it

```sh
uv sync
uv run pytest
```

The Colab notebook checks the GPU, prepares TinyStories, runs a 100-step smoke test,
then the full 327.68M-token run. Checkpoints, metrics, and samples are saved to Google Drive.

Data: [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
(`TinyStoriesV2-GPT4-train.txt`, `TinyStoriesV2-GPT4-valid.txt`).

## Roadmap

- [x] Tokenizer, Transformer, optimizer, training loop
- [x] Pretraining on TinyStories
- [ ] Supervised fine-tuning
- [ ] Reinforcement learning
- [ ] Mixture-of-experts variant

## Acknowledgment

The task specification and unit tests follow Stanford CS336 (Spring 2025)
Assignment 1, used under the MIT license in `LICENSE`.
