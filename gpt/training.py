"""Loss calculation, the training loop, the loss plot and checkpoints."""

import time

import matplotlib

matplotlib.use("Agg")  # save the plot to a file instead of opening a window
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from .config import (CHECKPOINT_FILE, DATA_URL, DEFAULT_DATA_FILE, GPT_CONFIG_124M,
                     PLOT_FILE, TRAIN_SETTINGS)
from .data import create_dataloader_v1, download_file
from .generation import generate, text_to_token_ids, token_ids_to_text
from .model import GPTModel


def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    return nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())


def calc_loss_loader(data_loader, model, device, num_batches=None):
    if len(data_loader) == 0:
        return float("nan")
    num_batches = len(data_loader) if num_batches is None else min(num_batches, len(data_loader))

    total_loss = 0.0
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i >= num_batches:
            break
        total_loss += calc_loss_batch(input_batch, target_batch, model, device).item()
    return total_loss / num_batches


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss


def generate_and_print_sample(model, tokenizer, device, start_context):
    """Print a short greedy sample so you can watch the model improve."""
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    token_ids = generate(model, encoded, max_new_tokens=50, context_size=context_size)
    print("  Sample:", token_ids_to_text(token_ids, tokenizer).replace("\n", " "))
    model.train()


def train_model_simple(model, train_loader, val_loader, optimizer, device, num_epochs,
                       eval_freq, eval_iter, start_context, tokenizer):
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()  # reset gradients from the previous batch
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()        # calculate gradients
            optimizer.step()       # update the weights
            tokens_seen += input_batch.numel()
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Epoch {epoch + 1} (step {global_step:06d}): "
                      f"train loss {train_loss:.3f}, val loss {val_loss:.3f}")

        generate_and_print_sample(model, tokenizer, device, start_context)

    return train_losses, val_losses, track_tokens_seen


def plot_losses(num_epochs, tokens_seen, train_losses, val_losses, path):
    epochs_seen = torch.linspace(0, num_epochs, len(train_losses)).tolist()
    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax1.plot(epochs_seen, train_losses, label="Training loss")
    ax1.plot(epochs_seen, val_losses, linestyle="-.", label="Validation loss")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")

    ax2 = ax1.twiny()  # second x-axis on top: tokens seen
    ax2.plot(tokens_seen, train_losses, alpha=0)
    ax2.set_xlabel("Tokens seen")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_training(args, tokenizer, device):
    if args.data is None:
        download_file(DATA_URL, DEFAULT_DATA_FILE)
        data_file = DEFAULT_DATA_FILE
    else:
        data_file = args.data
    text_data = data_file.read_text(encoding="utf-8")
    print(f"Data: {data_file.name}, {len(text_data):,} characters")

    split_idx = int(TRAIN_SETTINGS["train_ratio"] * len(text_data))
    context_length = GPT_CONFIG_124M["context_length"]

    torch.manual_seed(123)
    train_loader = create_dataloader_v1(
        text_data[:split_idx], tokenizer, batch_size=TRAIN_SETTINGS["batch_size"],
        max_length=context_length, stride=context_length, shuffle=True, drop_last=True)
    val_loader = create_dataloader_v1(
        text_data[split_idx:], tokenizer, batch_size=TRAIN_SETTINGS["batch_size"],
        max_length=context_length, stride=context_length, shuffle=False, drop_last=False)

    if len(train_loader) == 0 or len(val_loader) == 0:
        raise SystemExit("The text file is too short. Use a longer one "
                         "(at least a few thousand words).")
    print(f"Batches per epoch: {len(train_loader)} train, {len(val_loader)} validation")

    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    checkpoint = None
    if args.resume:
        if not CHECKPOINT_FILE.exists():
            raise SystemExit("No checkpoint to resume from. Train once without --resume.")
        checkpoint = torch.load(CHECKPOINT_FILE, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=TRAIN_SETTINGS["learning_rate"],
                                  weight_decay=TRAIN_SETTINGS["weight_decay"])
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        del checkpoint
        print(f"Resumed from {CHECKPOINT_FILE.name}")

    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    start_time = time.time()
    train_losses, val_losses, tokens_seen = train_model_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=args.epochs,
        eval_freq=TRAIN_SETTINGS["eval_freq"],
        eval_iter=TRAIN_SETTINGS["eval_iter"],
        start_context=TRAIN_SETTINGS["start_context"],
        tokenizer=tokenizer,
    )
    print(f"Training finished in {(time.time() - start_time) / 60:.1f} minutes")

    # Save the TRAINED model and optimizer
    CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    PLOT_FILE.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict()}, CHECKPOINT_FILE)
    plot_losses(args.epochs, tokens_seen, train_losses, val_losses, PLOT_FILE)
    print(f"Saved model to {CHECKPOINT_FILE.name} and loss plot to {PLOT_FILE.name}")


def load_trained_model(device):
    if not CHECKPOINT_FILE.exists():
        raise SystemExit("No trained model yet. Run: python train_llm.py train")
    checkpoint = torch.load(CHECKPOINT_FILE, map_location="cpu", weights_only=True)
    model = GPTModel(GPT_CONFIG_124M)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), GPT_CONFIG_124M
