"""Cycle28 G state shared by the game and the original packed, two-device H3 host."""

import hashlib
import importlib
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

import torch
from torch import nn

# Only the public trainable geometry loads in the Torch 2.9 provider process.
# Its original particle_sliders package, training and decoder pins remain intact.
SOURCES = {
    "8b5bdc5": (
        "250c0476d66b81bb43192e2487105c5d2f64f10f67b8e3c8d73bc7d043d5fa7e",
        "2c5809edd3818fab9efdd0c5234ea6b5027de5fc0130155e537950471018a371",
    ),
    "123a1c9": (
        "c3bc8b34fbde0dfdb72606acc14ac9eba3101d6d20d258c3c1ad67e81dc00f31",
        "2a091603c531c9a13066aad7ca9754f5412e68babb112d35c0686fa4b06780a5",
    ),
}


def pinned_geometry(directory):
    directory = Path(directory).resolve(strict=True)
    hashes = tuple(
        hashlib.sha256((directory / filename).read_bytes()).hexdigest()
        for filename in ("anima_v2.py", "reference.py")
    )
    revision = next((revision for revision, expected in SOURCES.items() if hashes == expected), None)
    if revision is None:
        raise ValueError("Unexpected public cycle28 source closure")
    name = "_h3av_cycle28_" + revision
    if name in sys.modules and sys.modules[name].__path__ != [str(directory)]:
        raise ValueError(
            "An H3 public geometry module from another source is already loaded"
        )
    if name not in sys.modules:
        package = ModuleType(name)
        package.__path__ = [str(directory)]
        sys.modules[name] = package
    return importlib.import_module(name + ".anima_v2")


class Bank(nn.Module):
    def __init__(self, profile, sites, device="cpu"):
        super().__init__()
        self.sites = tuple(tuple(site) for site in sites)
        self.particles = profile.shared_particles(device=device)
        self.branches = nn.ModuleList(
            [
                profile.Cycle28Branch(inputs, outputs).to(
                    device=device, dtype=torch.float32
                )
                for _, inputs, outputs in self.sites
            ]
        )
        self.names = tuple(name for name, _ in self.named_parameters())
        self.strength = 0.0

    @property
    def scale(self):
        return self.strength

    @contextmanager
    def scaled(self, strength):
        previous, self.strength = self.strength, float(strength)
        try:
            yield self
        finally:
            self.strength = previous

    @contextmanager
    def attach(self, modules):
        if tuple(modules) != tuple(site[0] for site in self.sites):
            raise ValueError("Native H3 projection order differs from the RAW")
        handles = []
        try:
            for module, branch in zip(modules.values(), self.branches, strict=True):

                def update(_, args, output, branch=branch):
                    if self.strength == 0:
                        return output
                    values = args[0].reshape(-1, branch.down.in_features)
                    # Retain the FP4 host's 512-row traffic bound across its two devices.
                    deltas = [
                        branch(chunk.to(self.particles), self.particles)
                        .mul(self.strength)
                        .to(output)
                        for chunk in values.split(512)
                    ]
                    return output + torch.cat(deltas).reshape_as(output)

                handles.append(module.register_forward_hook(update))
            yield self
        finally:
            for handle in reversed(handles):
                handle.remove()


def sites(transformer):
    modules = {}
    for path, attention in transformer.named_modules():
        if type(attention).__name__ == "MiniMaxH3Attention":
            for leaf in ("to_q", "to_k", "to_v", "to_out.0"):
                module = attention.get_submodule(leaf)
                if not isinstance(module, nn.Module) or not all(
                    hasattr(module, key) for key in ("in_features", "out_features")
                ):
                    raise ValueError(
                        f"Incomplete original H3 attention projection at {path}.{leaf}"
                    )
                modules[path + "." + leaf] = module
    if not modules:
        raise ValueError("No original MiniMax H3 native attention projections")
    return modules
