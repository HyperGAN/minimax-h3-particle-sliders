"""Merge the supervised H3 FL2VA attention LoRA consumed by AttnLoRANetwork."""
import json
import math

from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .minimax_h3_backend import DEFAULT_MODEL, LORA_LINEAR_NAMES

FORMAT = "minimax-h3-fl2va-attention-lora-v1"
DOWN = ".lora_down.weight"
UP = ".lora_up.weight"


def _source(path, supplied_alpha):
    with safe_open(str(path), framework="pt") as f:
        metadata = f.metadata() or {}
    state = load_file(str(path))
    targets = sorted(key[:-len(DOWN)] for key in state if key.endswith(DOWN))
    if not targets or set(state) != {name + side for name in targets for side in (UP, DOWN)}:
        raise ValueError("Expected paired MiniMax-H3 attention factors")
    ranks = set()
    for name in targets:
        down, up = state[name + DOWN], state[name + UP]
        if (not name.startswith("lora_h3-") or not any(
                name.endswith("-" + suffix.replace(".", "-")) for suffix in LORA_LINEAR_NAMES)
                or down.ndim != 2 or up.ndim != 2 or down.shape[0] < 1 or down.shape[0] != up.shape[1]
                or not down.is_floating_point() or down.dtype != up.dtype):
            raise ValueError(f"Invalid MiniMax-H3 attention factors at {name}")
        ranks.add(down.shape[0])
    if len(ranks) != 1:
        raise ValueError("The H3 runtime requires one rank across attention targets")
    rank = ranks.pop()
    if metadata.get("h3_lora") is not None:
        header = json.loads(metadata["h3_lora"])
        if (header["format"], header["model"], header["variant"], header["rank"]) != (
                FORMAT, DEFAULT_MODEL, "FL2VA", rank):
            raise ValueError("Incompatible MiniMax-H3 FL2VA adapter")
        alpha = header["alpha"]
        if supplied_alpha is not None and supplied_alpha != alpha:
            raise ValueError("Explicit source alpha conflicts with the stored H3 alpha")
    else:
        alpha = supplied_alpha
    if type(alpha) not in (float, int) or not math.isfinite(alpha):
        raise ValueError("Historical H3 weights omit network alpha; pass source_alphas from their training configs")
    return state, targets, rank, alpha


def merge(request):
    from particle_slider_merging.lora import concat_factors

    inputs = request["sources"]
    alphas = request.get("options", {}).get("source_alphas", [None] * len(inputs))
    if not isinstance(alphas, list) or len(alphas) != len(inputs):
        raise ValueError("source_alphas requires one entry per H3 input, in order")
    loaded = [_source(source["path"], alpha) for source, alpha in zip(inputs, alphas, strict=True)]
    targets = loaded[0][1]
    if any(keys != targets for _, keys, _, _ in loaded):
        raise ValueError("Incompatible H3 attention targets")
    rank = sum(r for _, _, r, _ in loaded)
    output = {}
    for target in targets:
        down, up = target + DOWN, target + UP
        factors = ((state[down], state[up], source["weight"] * alpha / r)
                   for (state, _, r, alpha), source in zip(loaded, inputs, strict=True))
        output[down], output[up] = concat_factors(factors, name=target)
    header = dict(format=FORMAT, model=DEFAULT_MODEL, variant="FL2VA", rank=rank, alpha=rank)
    save_file(output, str(request["output"]), metadata={"h3_lora": json.dumps(header)})
    return {"method": "exact_lora_concatenation",
            "scores": {"projections": len(targets), "rank": rank}, "runtime_options": {"lora_rank": rank, "lora_alpha": rank}}
