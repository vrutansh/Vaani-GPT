# Vaani GPT

Vaani GPT is an implementation of the GPT-2 architecture from scratch using Python and PyTorch. The project focuses on understanding and implementing the fundamental components of large language models, from tokenization and self-attention to autoregressive text generation.

**Live Demo:** [vaani-gpt.vercel.app](https://vaani-gpt.vercel.app/)

## Core Concepts

- Tokenization and token embeddings
- Positional embeddings
- Causal multi-head self-attention
- Transformer blocks
- Layer normalization and residual connections
- Next-token prediction
- Language model training
- Autoregressive text generation

## Architecture

```
Input Text
    ↓
Tokenization
    ↓
Token + Positional Embeddings
    ↓
Transformer Blocks
    ├── Multi-Head Self-Attention
    ├── Layer Normalization
    ├── Feed-Forward Network
    └── Residual Connections
    ↓
Final Layer Normalization
    ↓
Language Modeling Head
    ↓
Next Token Prediction
```

## Tech Stack

- Python
- PyTorch
- GPT-2 Transformer Architecture

## Getting Started

```bash
git clone https://github.com/vrutansh/Vaani-GPT.git
cd Vaani-GPT
```

## Objective

The objective of Vaani GPT is to explore how large language models work under the hood by implementing the transformer architecture from the ground up, understanding the mathematics behind attention mechanisms, and exploring language model training and inference.

Rather than relying on existing model abstractions, this project focuses on understanding the underlying architecture and engineering principles that power modern language models.

## Author

**Vrutansh Patel**

[GitHub](https://github.com/vrutansh) | [Portfolio](https://vrutanshpatel.onrender.com/)
