"""Loading OpenAI's pretrained GPT-2 weights (from Hugging Face, no TensorFlow needed)."""

import torch

from .config import GPT_CONFIG_124M, PRETRAINED_DIR
from .data import download_file
from .model import GPTModel


GPT2_SIZES = {
    "small": ("gpt2", {"emb_dim": 768, "n_layers": 12, "n_heads": 12}),
    "medium": ("gpt2-medium", {"emb_dim": 1024, "n_layers": 24, "n_heads": 16}),
    "large": ("gpt2-large", {"emb_dim": 1280, "n_layers": 36, "n_heads": 20}),
    "xl": ("gpt2-xl", {"emb_dim": 1600, "n_layers": 48, "n_heads": 25}),
}


def load_weights_into_gpt(gpt, weights):
    """Copy OpenAI's GPT-2 weights (Hugging Face names) into our GPTModel."""
    w = {name.removeprefix("transformer."): tensor for name, tensor in weights.items()}

    @torch.no_grad()
    def assign(target, source):
        if target.shape != source.shape:
            raise ValueError(f"Shape mismatch: {target.shape} vs {source.shape}")
        target.copy_(source)

    assign(gpt.pos_emb.weight, w["wpe.weight"])
    assign(gpt.tok_emb.weight, w["wte.weight"])

    # GPT-2 stores its linear layers as (in, out), PyTorch as (out, in), hence .T
    for b, block in enumerate(gpt.trf_blocks):
        prefix = f"h.{b}."

        # Query, key and value weights are stored together: split into three
        q_w, k_w, v_w = w[prefix + "attn.c_attn.weight"].chunk(3, dim=-1)
        q_b, k_b, v_b = w[prefix + "attn.c_attn.bias"].chunk(3, dim=-1)
        for layer, weight, bias in ((block.att.W_query, q_w, q_b),
                                    (block.att.W_key, k_w, k_b),
                                    (block.att.W_value, v_w, v_b)):
            assign(layer.weight, weight.T)
            assign(layer.bias, bias)

        for layer, name in ((block.att.out_proj, "attn.c_proj"),
                            (block.ff.layers[0], "mlp.c_fc"),
                            (block.ff.layers[2], "mlp.c_proj")):
            assign(layer.weight, w[prefix + name + ".weight"].T)
            assign(layer.bias, w[prefix + name + ".bias"])

        for norm, name in ((block.norm1, "ln_1"), (block.norm2, "ln_2")):
            assign(norm.scale, w[prefix + name + ".weight"])
            assign(norm.shift, w[prefix + name + ".bias"])

    assign(gpt.final_norm.scale, w["ln_f.weight"])
    assign(gpt.final_norm.shift, w["ln_f.bias"])
    assign(gpt.out_head.weight, w["wte.weight"])  # weight tying, as in GPT-2


def load_pretrained_model(size, device):
    from safetensors.torch import load_file

    repo, size_config = GPT2_SIZES[size]
    path = PRETRAINED_DIR / f"{repo}.safetensors"
    download_file(
        f"https://huggingface.co/openai-community/{repo}/resolve/main/model.safetensors",
        path,
    )

    # OpenAI's models use a 1024-token context and query/key/value biases
    config = {**GPT_CONFIG_124M, **size_config, "context_length": 1024, "qkv_bias": True}
    gpt = GPTModel(config)
    load_weights_into_gpt(gpt, load_file(path))
    return gpt.to(device).eval(), config
