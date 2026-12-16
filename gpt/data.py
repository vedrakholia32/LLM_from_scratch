"""Downloading files and turning text into (input, target) training batches."""

import requests
import torch
from torch.utils.data import DataLoader, Dataset


def download_file(url, path):
    """Download url to path, unless the file is already there."""
    if path.exists():
        return
    print(f"Downloading {url}")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")  # so a broken download is never reused
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        done = 0
        with open(partial, "wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                file.write(chunk)
                done += len(chunk)
                if total > 10_000_000:
                    print(f"\r  {min(100, 100 * done / total):.0f}%", end="", flush=True)
    if total > 10_000_000:
        print()
    partial.replace(path)


class GPTDatasetV1(Dataset):
    """Cut the tokenized text into (input, target) pairs with a sliding window.

    The target is the input shifted by one token: the model learns to predict
    the next token at every position.
    """

    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})

        for i in range(0, len(token_ids) - max_length, stride):
            self.input_ids.append(torch.tensor(token_ids[i:i + max_length]))
            self.target_ids.append(torch.tensor(token_ids[i + 1:i + max_length + 1]))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader_v1(txt, tokenizer, batch_size=4, max_length=256,
                         stride=128, shuffle=True, drop_last=True, num_workers=0):
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle and len(dataset) > 0,
                      drop_last=drop_last, num_workers=num_workers)
