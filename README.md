# GPT from scratch

A small GPT-2–style model trained on TinyStories.

## Layout

```
LLM/
├── train_llm.py        # the command you run: train / generate / pretrained
├── plot_loss_3d.py     # 3D loss-landscape plot of the trained model
├── requirements.txt
├── gpt/                # the code, one file per job
│   ├── config.py       #   settings, model size, file locations  <- edit settings here
│   ├── data.py         #   downloading and batching text
│   ├── model.py        #   the GPT model (attention, transformer blocks)
│   ├── generation.py   #   writing text with a model
│   ├── training.py     #   training loop, loss plot, checkpoints
│   └── pretrained.py   #   loading OpenAI's GPT-2 weights
├── data/               # training text (stories.txt, TinyStories-valid.txt)
├── checkpoints/        # your trained models (model_and_optimizer.pth, best_model.pth)
├── pretrained/         # downloaded OpenAI GPT-2 weights (gpt2.safetensors)
└── plots/              # loss-plot.png, loss-3d.png
```

## Setup

Needs Python 3.9 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python train_llm.py train --data data/stories.txt     # train
python train_llm.py train --resume                    # continue from checkpoints/model_and_optimizer.pth
python train_llm.py generate "Once upon a time"       # generate with your model
python train_llm.py pretrained "Once upon a time"     # generate with OpenAI's GPT-2
python plot_loss_3d.py                                # 3D loss plot -> plots/loss-3d.png
```

## Data and model files

These are not in the repo (they are too large); the scripts create the folders when needed.

- **`data/`**: training text. With no `--data` option, `train_llm.py` downloads the small
  sample text `the-verdict.txt`. For stories, download `TinyStories-valid.txt` from the
  [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories) into `data/`.
- **`checkpoints/`**: written by `python train_llm.py train`.
- **`pretrained/`**: GPT-2 weights, downloaded automatically by `python train_llm.py pretrained`.

## Credits

Based on Sebastian Raschka's [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)
(the book *Build a Large Language Model (From Scratch)*).
# LLM_from_scratch
