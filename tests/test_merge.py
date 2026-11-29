import pytest
import torch
from safetensors.torch import load_file

from conceptmod.textsliders.merge import merge
from conceptmod.textsliders.minimax_h3_backend import MiniMaxH3Backend


def test_native_h3_reload_and_signed_rank_alpha(tmp_path):
    sources = []
    for i, (rank, alpha, weight) in enumerate(((3, 6., -.5), (2, 1., 1.25))):
        torch.manual_seed(17 + i)
        model = MiniMaxH3Backend(dummy=True, lora_rank=rank, lora_alpha=alpha)
        path = tmp_path / f"source-{i}.safetensors"
        model.network.save_weights(str(path))
        sources.append(dict(path=str(path), weight=weight))
    out = tmp_path / "merged.safetensors"
    request = dict(sources=sources, options={}, output=out)
    with pytest.raises(ValueError, match="source_alphas"):
        merge(request)
    request["options"]["source_alphas"] = [6., 1.]
    result = merge(request)
    runtime = MiniMaxH3Backend(dummy=True, **result["runtime_options"])
    runtime.load_trained(str(out))
    states = [load_file(src["path"]) for src in sources]
    for layer in runtime.network.loras:
        x = torch.randn(2, layer.lora_down.in_features)
        down, up = [f"{layer.lora_name}.lora_{side}.weight" for side in ("down", "up")]
        expected = sum((x @ state[down].T @ state[up].T) * gain for gain, state in zip((-1., .625), states))
        actual = layer.forward(x) - layer.org_forward(x)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
