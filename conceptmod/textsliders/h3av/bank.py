"""Shared-net joint2 (fresh) and archived cycle28 G state for the packed, two-device H3 host."""

import hashlib
import importlib
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

import torch
from torch import nn

JOINT2 = "particle-joint2-r16-v1"
CYCLE28 = "anima-2b-v2"

# Only the public trainable geometry loads in the Torch 2.9 provider process.
# Its original particle_sliders package, training and decoder pins remain intact.
# Each closure lists the module and every core file it imports, by sha256.
_V180_SOURCES = {
    "joint2.py": "dec278a1a330ec123e9f3695cc9a517d681cfb030f0b2acb4738cc7f0ece7dd7",
    "anima_v2.py": "f191d94f357b6487f086268df3b79d144e1edcfa90a924627f972a3e8c71f825",
    "reference.py": "0c97a61475520cfe7ef52fd7380939b1f875e9e54cdaf774da1d2f914ff9e8e0",
    "_release.py": "db6f43d6417c734500ea4e91ea5e36d1abd3bc9f1767c02474542f214c68595d",
    "engine_release.json": "69ac5da5c4ba0630c1e2187b21ff3faa4f2ab6dabbd6657a578ff3801424eec4"
}
_CURRENT_SOURCES = {
    "joint2.py": "743134f6239e7e36194026e8a66ba78f3b245398c5ef2dc8635b5f624745a617",
    "anima_v2.py": "cacda3bdd49b292702c89fcccb2770e7514528d1313305ed8b08f4c89e716eaa",
    "reference.py": "0c97a61475520cfe7ef52fd7380939b1f875e9e54cdaf774da1d2f914ff9e8e0",
    "_release.py": "2cc14538e5e4c67b4fa1c8701347f4dff3ecbb71c0f86428fbbe479558afa481",
    "engine_release.json": "b44c44f10b57dcc688e15694abd3aedc9a76edbbcca18ed7f9b94de11372a71d"
}
SOURCES = {
    CYCLE28: (
        "anima_v2",
        ("anima_v2.py", "reference.py"),
        {
            "8b5bdc5": (
                "250c0476d66b81bb43192e2487105c5d2f64f10f67b8e3c8d73bc7d043d5fa7e",
                "2c5809edd3818fab9efdd0c5234ea6b5027de5fc0130155e537950471018a371",
            ),
            "123a1c9": (
                "c3bc8b34fbde0dfdb72606acc14ac9eba3101d6d20d258c3c1ad67e81dc00f31",
                "2a091603c531c9a13066aad7ca9754f5412e68babb112d35c0686fa4b06780a5",
            ),
            # Same anima_v2.py; reference.py only adds the joint2 critic after RoutedMLP.
            "81cd83f": (
                "c3bc8b34fbde0dfdb72606acc14ac9eba3101d6d20d258c3c1ad67e81dc00f31",
                "76bc660d83b1083b65b6968587d7a63ecef1b552a623a70e45f7625346d6c027",
            ),
        },
    ),
    JOINT2: (
        "joint2",
        ("joint2.py", "anima_v2.py", "reference.py"),
        {
            "81cd83f": (
                "ee8de260250d4595eaccf8b5457f6022cefbea310c42eb20b63411a96ed5ef75",
                "c3bc8b34fbde0dfdb72606acc14ac9eba3101d6d20d258c3c1ad67e81dc00f31",
                "76bc660d83b1083b65b6968587d7a63ecef1b552a623a70e45f7625346d6c027",
            ),
        },
    ),
}


def pinned_geometry(directory, formulation=CYCLE28):
    if formulation not in SOURCES:
        raise ValueError(f"Unknown H3 formulation {formulation!r}")
    module, filenames, revisions = SOURCES[formulation]
    directory = Path(directory).resolve(strict=True)
    hashes = tuple(
        hashlib.sha256((directory / filename).read_bytes()).hexdigest()
        for filename in filenames
    )
    revision = next((revision for revision, expected in revisions.items() if hashes == expected), None)
    # Both v20 profiles import the release stamp from their own engine.
    for commit, sources in (("9e3a898", _CURRENT_SOURCES), ("9700a8e", _V180_SOURCES)):
        if hashes == tuple(sources[filename] for filename in filenames):
            if all(hashlib.sha256((directory / filename).read_bytes()).hexdigest()
                   == sources[filename] for filename in ("_release.py", "engine_release.json")):
                revision = commit
                break
    if revision is None:
        raise ValueError(f"Unexpected public {module} source closure")
    name = f"_h3av_{module}_{revision}"
    if name in sys.modules and sys.modules[name].__path__ != [str(directory)]:
        raise ValueError(
            "An H3 public geometry module from another source is already loaded"
        )
    if name not in sys.modules:
        package = ModuleType(name)
        package.__path__ = [str(directory)]
        sys.modules[name] = package
    return importlib.import_module(name + "." + module)


class Bank(nn.Module):
    def __init__(self, profile, sites, device="cpu"):
        super().__init__()
        self.sites = tuple(tuple(site) for site in sites)
        self.formulation = profile.PROFILE
        self.particles = profile.shared_particles(device=device)
        if self.formulation == JOINT2:
            # The bank owns the ONE shared mixing net; branches hold it unregistered.
            self.net = profile.shared_net(device=device)

            def branch(inputs, outputs):
                return profile.SharedNetBranch(inputs, outputs, self.net)

        elif self.formulation == CYCLE28:
            branch = profile.Cycle28Branch
        else:
            raise ValueError(f"Unknown H3 formulation {self.formulation!r}")
        self.branches = nn.ModuleList(
            [
                branch(inputs, outputs).to(device=device, dtype=torch.float32)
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
