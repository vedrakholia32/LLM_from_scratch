"""Settings: file locations, model size, training and generation options."""

from pathlib import Path

import torch


# All paths are relative to the project folder, whichever folder you run from.
HERE = Path(__file__).resolve().parent.parent
DATA_DIR = HERE / "data"                # training text files
CHECKPOINT_DIR = HERE / "checkpoints"   # your trained models
PRETRAINED_DIR = HERE / "pretrained"    # downloaded OpenAI GPT-2 weights
PLOTS_DIR = HERE / "plots"              # loss plots
DEFAULT_DATA_FILE = DATA_DIR / "the-verdict.txt"
DATA_URL = (
    "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/"
    "ch02/01_main-chapter-code/the-verdict.txt"
)
CHECKPOINT_FILE = CHECKPOINT_DIR / "model_and_optimizer.pth"
PLOT_FILE = PLOTS_DIR / "loss-plot.png"

GPT_CONFIG_124M = {
    "vocab_size": 50257,    # GPT-2 BPE vocabulary size
    "context_length": 256,  # shortened from 1024 so it trains on a laptop
    "emb_dim": 384,         # embedding dimension
    "n_heads": 6,           # attention heads
    "n_layers": 6,          # transformer blocks
    "drop_rate": 0.1,       # dropout rate
    "qkv_bias": False,      # bias in the query/key/value layers
}

TRAIN_SETTINGS = {
    "num_epochs": 10,
    "batch_size": 2,        # lower to 1 if your Mac runs out of memory
    "learning_rate": 0.0004,
    "weight_decay": 0.1,
    "train_ratio": 0.90,    # 90% of the text for training, 10% for validation
    "eval_freq": 50,        # print the losses every 50 steps
    "eval_iter": 5,         # batches used for each loss estimate
    "start_context": "Spot saw the shiny car and said,",
}

GENERATE_SETTINGS = {
    "max_new_tokens": 100,
    "temperature": 0.7,     # 0 = always the most likely token, higher = more random
    "top_k": 25,            # sample only from the 25 most likely tokens
}


def pick_device(name="auto"):
    """Use an NVIDIA GPU or the Apple Silicon GPU (MPS) if there is one, else the CPU."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
