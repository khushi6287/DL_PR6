# Deep Learning Practical Report 6 — Transformer Project

## Project Overview

This project explores how Transformer models work using pretrained Hugging Face models. It covers tokenisation, self-attention, multi-head attention, positional encoding, layer normalisation, encoder and decoder architectures, and inference.

**No model training or fine-tuning is required.** The practical focuses on inspecting pretrained models, implementing key operations with NumPy, and evaluating model behaviour.

## Models Used

| Hugging Face model ID | Architecture | Purpose |
|---|---|---|
| `distilbert-base-uncased-finetuned-sst-2-english` | Encoder-only | Sentiment analysis, tokenizer and attention inspection |
| `gpt2` | Decoder-only | Causal/masked self-attention and text generation |
| `t5-small` | Encoder-decoder | Cross-attention, translation and summarisation |

If a substitute model is used, update this table with the exact model ID used in the notebook.

## Dataset

- **IMDB dataset:** A shuffled sample of 200 movie reviews, loaded with the Hugging Face `datasets` library.
- **Custom text:** Three real text passages selected for the mini application and inference demonstration.

## Main Topics Covered

- Transformer introduction, history, impact and limitations
- Hugging Face pipeline and tokenizer
- Self-attention and scaled dot-product attention implemented with NumPy
- Scaling by `sqrt(d_k)` and comparison with Luong attention
- Multi-head attention and inspection of real attention heads
- Sinusoidal and learned positional embeddings
- Layer Normalization and comparison with Batch Normalization
- Transformer encoder and masked/causal self-attention
- Cross-attention and Transformer decoder
- Greedy decoding and other decoding strategies
- Pretrained model evaluation and inference
- Context-length/truncation and inference-time experiments
- Mini text toolkit using pretrained models

## Tools and Libraries

- Python 3.9+
- Jupyter Notebook or Google Colab
- Hugging Face Transformers
- Hugging Face Datasets
- PyTorch
- NumPy and pandas
- Matplotlib and seaborn
- scikit-learn

## Installation

```bash
pip install transformers torch datasets matplotlib seaborn numpy pandas scikit-learn
```

## How to Run

1. Clone or download this repository.
2. Install the libraries listed above.
3. Open `DL_PR6.ipynb` in Jupyter Notebook or Google Colab.
4. Run the notebook cells from top to bottom.
5. An internet connection is required for the first download of the public Hugging Face models and dataset. The downloaded models are cached locally for later use.
6. Review the generated attention heatmaps, plots, evaluation metrics and inference examples.

The practical is designed to run on a normal laptop CPU. Google Colab is optional.

## Repository Structure

```text
.
├── README.md
├── DL_PR6.ipynb
├── DL_PR6.html
├── requirements.txt
└── plots/
    ├── attention_scratch.png
    ├── attention_heads.png
    ├── positional_encoding.png
    ├── causal_mask.png
    ├── cross_attention.png
    ├── truncation_accuracy.png
    └── time_vs_length.png
```

The plots folder is populated when the notebook is run and figures are saved.

## Results

Add your actual notebook results here after running all experiments.

- **Evaluation metrics:** Accuracy, precision, recall and F1-score.
- **Measured limitations:** Record the observed effect of input truncation/context length and the relationship between input length and inference time.
- **Attention visualisations:** Include captions explaining the attention patterns shown in the saved plots.

Do not enter estimated or example values as measured results.

