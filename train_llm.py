"""
GPT from scratch (GPT-2 "124M" architecture), ready to run in VS Code.

SETUP (once, in the VS Code terminal, inside this folder)
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

RUN
    python train_llm.py                                       # train (same as the VS Code Run button)
    python train_llm.py train --data mybook.txt               # train on your own text file
    python train_llm.py train --resume                        # continue from the saved checkpoint
    python train_llm.py generate "Every effort moves you"     # write text with YOUR trained model
    python train_llm.py pretrained "Every effort moves you"   # write text with OpenAI's GPT-2 weights


CODE LAYOUT (in the gpt/ folder)
    config.py       settings and file locations     generation.py   text generation
    data.py         data loading                    training.py     training
    model.py        the GPT model                   pretrained.py   OpenAI's GPT-2 weights
"""

import argparse
from pathlib import Path

import tiktoken
import torch

from gpt.config import GENERATE_SETTINGS, TRAIN_SETTINGS, pick_device
from gpt.generation import generate, text_to_token_ids, token_ids_to_text
from gpt.pretrained import GPT2_SIZES, load_pretrained_model
from gpt.training import load_trained_model, run_training


def main():
    parser = argparse.ArgumentParser(description="Train and run a GPT built from scratch.")
    parser.add_argument("mode", nargs="?", default="train",
                        choices=["train", "generate", "pretrained"])
    parser.add_argument("prompt", nargs="?", default="Every effort moves you",
                        help="start text for generate / pretrained")
    parser.add_argument("--data", type=Path, help="your own .txt file to train on")
    parser.add_argument("--epochs", type=int, default=TRAIN_SETTINGS["num_epochs"])
    parser.add_argument("--resume", action="store_true", help="continue from the checkpoint")
    parser.add_argument("--size", default="small", choices=list(GPT2_SIZES),
                        help="GPT-2 size for the pretrained mode")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    args = parser.parse_args()

    device = pick_device(args.device)
    tokenizer = tiktoken.get_encoding("gpt2")
    print(f"Using device: {device}")

    if args.mode == "train":
        run_training(args, tokenizer, device)
        return

    if args.mode == "generate":
        model, config = load_trained_model(device)
    else:
        model, config = load_pretrained_model(args.size, device)

    torch.manual_seed(123)  # delete this line to get different text on every run
    token_ids = generate(
        model=model,
        idx=text_to_token_ids(args.prompt, tokenizer).to(device),
        context_size=config["context_length"],
        eos_id=50256,
        **GENERATE_SETTINGS,
    )
    print("\n" + token_ids_to_text(token_ids, tokenizer))


if __name__ == "__main__":
    main()