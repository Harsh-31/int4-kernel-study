"""Real Llama-3-8B layer weights, in our [K, N] layout, for quality checks.

    from common.real_weights import load_layer
    weights = load_layer(0)   # {"attn_qkv": W [4096, 6144] FP16, "attn_out": ..., ...}

Speed tests keep using random weights (CLAUDE.md); these are only for checking
quality: how much error 4-bit adds on real weights, and whether every kernel
still computes correctly with them.

How the four study layers come out of one Llama decoder layer
-------------------------------------------------------------
Hugging Face stores every linear layer's weight as [out_features, in_features];
our layout is W [K, N] = [in, out], so each one is transposed.

  attn_qkv  = q_proj, k_proj, v_proj stacked:   4096 -> 4096 + 1024 + 1024 = 6144
  attn_out  = o_proj:                           4096 -> 4096
  mlp_up    = gate_proj, up_proj stacked:       4096 -> 14336 + 14336 = 28672
  mlp_down  = down_proj:                       14336 -> 4096

(k and v are smaller than q because Llama-3 uses grouped-query attention.)
The shapes are checked against config/workloads.yaml.

Download and cache
------------------
The model is split into four ~5 GB safetensors files. We read the model's
index file to find which file(s) hold the requested layer, download only those
(into the normal Hugging Face cache), and read only the needed tensors. The
four matrices are then saved to models/llama3-8b_layer<L>.safetensors (~440 MB
per layer). Later calls, and the GPU job, read that small file instead.
models/ and *.safetensors are in .gitignore: Meta's license does not allow
redistributing the weights, so they must never be committed.

The cache folder can be changed with the INT4_REAL_WEIGHTS_DIR environment
variable (e.g. to point a GPU job at a copy of the cached files).
"""

import json
import os
from pathlib import Path

import torch

from common.config import REPO_ROOT, load_config

# Study layer -> the Hugging Face projections stacked (along the output dim) to form it.
PROJECTIONS = {
    "attn_qkv": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "attn_out": ("self_attn.o_proj",),
    "mlp_up":   ("mlp.gate_proj", "mlp.up_proj"),
    "mlp_down": ("mlp.down_proj",),
}


def cache_dir() -> Path:
    return Path(os.environ.get("INT4_REAL_WEIGHTS_DIR", REPO_ROOT / "models"))


def cache_path(layer_idx: int) -> Path:
    return cache_dir() / f"llama3-8b_layer{layer_idx}.safetensors"


def _download_layer(model: str, layer_idx: int) -> dict[str, torch.Tensor]:
    """Read one decoder layer's projections from the Hugging Face model files."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    index_file = hf_hub_download(model, "model.safetensors.index.json")
    weight_map = json.loads(Path(index_file).read_text())["weight_map"]

    names = {proj: f"model.layers.{layer_idx}.{proj}.weight"
             for projs in PROJECTIONS.values() for proj in projs}
    missing = [n for n in names.values() if n not in weight_map]
    if missing:
        raise KeyError(f"{model} has no tensors {missing}; is layer {layer_idx} in range?")

    tensors = {}
    for shard in sorted({weight_map[n] for n in names.values()}):
        print(f"[real_weights] downloading {model}/{shard} (once; then cached)")
        path = hf_hub_download(model, shard)
        with safe_open(path, framework="pt") as f:
            for proj, name in names.items():
                if weight_map[name] == shard:
                    tensors[proj] = f.get_tensor(name)

    layers = {}
    for layer, projs in PROJECTIONS.items():
        # Stack along out_features ([out, in]), then transpose to our [K, N].
        w = torch.cat([tensors[p] for p in projs], dim=0).t().contiguous()
        layers[layer] = w.to(torch.float16)   # Llama-3 is stored in BF16
    return layers


def load_layer(layer_idx: int, download: bool = True) -> dict[str, torch.Tensor]:
    """The four study matrices of decoder layer `layer_idx`, each [K, N] FP16 on the CPU.

    Reads the cached file if it exists; otherwise downloads (unless
    download=False, as on the GPU job, which must not download) and
    writes the cache.
    """
    from safetensors.torch import load_file, save_file

    path = cache_path(layer_idx)
    if path.exists():
        layers = load_file(str(path))
    elif not download:
        raise FileNotFoundError(f"{path} not found; create it first on your computer with "
                                "python -m analysis.real_weight_error")
    else:
        layers = _download_layer(load_config()["real_weights"]["model"], layer_idx)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(layers, str(path))
        print(f"[real_weights] saved {path}")

    # The matrices must have exactly the study's shapes.
    for name, shape in load_config()["layers"].items():
        expected = (shape["K"], shape["N"])
        if tuple(layers[name].shape) != expected:
            raise ValueError(f"layer {layer_idx} {name}: shape {tuple(layers[name].shape)}, "
                             f"config says {expected}")
    return {name: layers[name] for name in load_config()["layers"]}
