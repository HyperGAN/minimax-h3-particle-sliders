"""Diffusers-free H3 FP4 owner checks: joint2 fresh fits and archived cycle28 RAW replay.

A pure-torch stand-in host exposes MiniMaxH3Attention Q/K/V/O sites so the real
two-process engine, bank, critic and renderer run without the native model.
"""

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import socket
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("particle_sliders.joint2")
pytest.importorskip("particlegan")

from particle_sliders import anima_v2, joint2
from particle_sliders.engine import _hash
from particle_sliders.export_v2 import EXPORT_V2, verify_receipt

from conceptmod.textsliders.h3av import native
from conceptmod.textsliders.h3av.bank import CYCLE28, JOINT2, Bank, pinned_geometry, sites
from conceptmod.textsliders.h3av.engine import AVCritic, AVJoint2Critic
from conceptmod.textsliders.h3av.native import _description, serve
from conceptmod.textsliders.h3av.wire import Channel

LAYOUT = [2, 4, 2, 2]
CORE = Path(joint2.__file__).resolve().parent
SCHEMAS = {JOINT2: "H3-FP4-joint2", CYCLE28: "H3-FP4-anima-v2"}


class MiniMaxH3Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.to_q, self.to_k, self.to_v = (nn.Linear(width, width) for _ in range(3))
        self.to_out = nn.ModuleList([nn.Linear(width, width)])

    def forward(self, x):
        return x + self.to_out[0](torch.tanh(self.to_q(x) * self.to_k(x)) + self.to_v(x))


class TinyH3(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(MiniMaxH3Attention(8) for _ in range(2))
        self.head = nn.Linear(8, 12)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.head(x)


def model_and_rows():
    torch.manual_seed(11)
    model = TinyH3().requires_grad_(False).eval()
    with torch.no_grad():
        rows = []
        for _ in range(2):
            prompt = torch.randn(1, 8)
            rows.append(SimpleNamespace(prompt=prompt, target=model(prompt + 1), neutral=model(prompt)))
    return model, rows


def test_pinned_geometry_closures_on_the_installed_core():
    fresh, archived = pinned_geometry(CORE, JOINT2), pinned_geometry(CORE, CYCLE28)
    assert fresh.PROFILE == JOINT2 and fresh.geometry() == joint2.geometry()
    assert archived.PROFILE == CYCLE28 and archived.geometry() == anima_v2.geometry()
    with pytest.raises(ValueError, match="Unknown H3 formulation"):
        pinned_geometry(CORE, "particle-joint-1600-v1")


def test_joint2_bank_owns_one_shared_net_and_bank_and_starts_at_zero():
    model, rows = model_and_rows()
    modules = sites(model)
    assert len(modules) == 8
    bank = Bank(pinned_geometry(CORE, JOINT2), _description(modules))
    branches = list(bank.branches)
    assert {id(b.net) for b in branches} == {id(bank.net)}
    assert tuple(bank.particles.shape) == (joint2.PARTICLES, joint2.PARTICLE_DIM)
    keys = set(bank.state_dict())
    assert sum(k.startswith("net.") for k in keys) == len(list(bank.net.state_dict()))
    assert not any(".net." in k or "_net" in k for k in keys if k.startswith("branches."))
    with bank.attach(modules), torch.no_grad(), bank.scaled(1.0):
        assert torch.equal(model(rows[0].prompt), rows[0].neutral)


def test_av_critics_keep_the_field_and_joint2_is_zero_at_the_target():
    torch.manual_seed(3)
    target, neutral = torch.randn(3, 12), torch.randn(3, 12)
    condition = anima_v2.pair_condition(target, neutral)
    fresh = AVJoint2Critic(LAYOUT)
    assert isinstance(fresh, joint2.JointComparatorCritic) and fresh.channels == 4
    assert isinstance(AVCritic(LAYOUT), anima_v2.PairedFormCritic)
    zero = fresh(torch.zeros(3, 12), condition)
    assert torch.equal(zero, torch.zeros_like(zero))
    residual = torch.randn(3, 12)
    swapped = anima_v2.pair_condition(target + residual, neutral)
    torch.testing.assert_close(fresh(-residual, swapped), -fresh(residual, condition))


def _train(model, rows, formulation, output, stop, resume=None):
    modules = sites(model)
    identity = {"model": "tiny-H3", "sites": _description(modules), "layout": LAYOUT,
                "runtime": {"source": "tiny H3"}, "product_sources": native._product_sources()}
    config = {"seed": 9, "steps": 2, "batch": 2, "recipe_overrides": {}}
    parent, child = socket.socketpair()
    with parent, child:
        process = subprocess.Popen(
            [sys.executable, "-m", "conceptmod.textsliders.h3av.engine", "--fd", str(child.fileno())],
            pass_fds=(child.fileno(),),
        )
        child.close()
        channel = Channel(parent)
        try:
            profile = pinned_geometry(channel.receive()["core"], formulation)
            bank = Bank(profile, identity["sites"])
            with bank.attach(modules), bank.scaled(1.0):
                adapter = SimpleNamespace(generated=lambda row: model(row.prompt))
                steps = serve(channel, adapter, bank, rows, {
                    "profile": formulation,
                    "config": config,
                    "identity": identity,
                    "pairs": [(r.target, r.neutral) for r in rows],
                    "groups": list(range(len(rows))),
                    "output": str(output),
                    "stop_after": stop,
                    "resume": str(resume) if resume else None,
                }, check=lambda _: None)
            assert steps == stop
            assert process.wait(timeout=600) == 0
            full = torch.load(output / "training.pt", weights_only=True)
            if formulation == JOINT2:
                assert _hash(bank.state_dict()) == _hash(full["game"]["network"])
            return profile, identity
        finally:
            channel.close()
            if process.poll() is None:
                process.terminate()
                process.wait()


@pytest.mark.parametrize("formulation", [JOINT2, CYCLE28])
def test_two_process_step_resume_raw_and_replay(tmp_path, monkeypatch, formulation):
    torch.set_num_threads(1)
    model, rows = model_and_rows()
    whole, split = tmp_path / "whole", tmp_path / "split"
    profile, identity = _train(model, rows, formulation, whole, 2)
    _train(model, rows, formulation, split, 1)
    _train(model, rows, formulation, split, 2, resume=split / "training.pt")
    full = torch.load(split / "training.pt", weights_only=True)
    assert _hash(full["game"]) == _hash(torch.load(whole / "training.pt", weights_only=True)["game"])
    assert full["schema"] == SCHEMAS[formulation] + "-FULL"
    assert full["contract"]["profile"] == profile.geometry()
    assert full["game"]["config"]["pg_version"] == "0.18.1"
    assert (full["game"]["config"]["sigma"], full["game"]["config"]["response_scale"]) == (0.15, 1.0)
    raw = torch.load(split / "adapter.pt", weights_only=True)
    uninterrupted = torch.load(whole / "adapter.pt", weights_only=True)
    assert raw["schema"] == SCHEMAS[formulation] + "-RAW" and raw["completed_steps"] == 2
    assert raw["profile"]["formulation" if formulation == JOINT2 else "spectral_norm"]
    assert raw["state"].keys() == uninterrupted["state"].keys()
    assert all(torch.equal(v, uninterrupted["state"][k]) for k, v in raw["state"].items())
    if formulation == JOINT2:
        assert full["contract"]["export_policy"] == EXPORT_V2
        proof = verify_receipt(split / "adapter.pt")
        assert proof["status"] == "calibrated" and proof["report"]["num_sites"] == 8
        assert any(not torch.equal(v, full["game"]["network"][name])
                   for name, v in raw["state"].items() if name.endswith(".up.weight"))
        assert all(torch.equal(v, full["game"]["network"][name])
                   for name, v in raw["state"].items() if not name.endswith(".up.weight"))
        assert proof["completed_steps"] == 2
        assert proof["full_sha256"] == sha256((split / "training.pt").read_bytes()).hexdigest()
        assert raw["profile"]["formulation"] == JOINT2 and raw["profile"]["critic"] == "joint2"
        assert any(k.startswith("net.") for k in raw["state"])
    else:
        assert "export_policy" not in full["contract"]
        assert not (split / "adapter.pt.export-v2.json").exists()

    # Replay through the renderer with the host's identity and product sources.
    modules = sites(model)
    runtime = SimpleNamespace(
        identity={"source": "tiny H3"}, device=torch.device("cpu"),
        render_latents=lambda prompt, **_: model(prompt),
    )

    @contextmanager
    def fixture_runtime(*_):
        yield runtime, modules, LAYOUT

    monkeypatch.setattr(native, "runtime_scope", fixture_runtime)
    monkeypatch.setattr(native, "_layout", lambda shape: shape)
    artifact = split / "adapter.pt"
    assert raw["host"] == identity

    def render(strength):
        return native.render_latents(None, artifact=artifact, core_directory=CORE, options={},
                                     prompt=rows[0].prompt, seed=0, strength=strength)

    torch.testing.assert_close(render(0.0), rows[0].neutral, rtol=0, atol=0)
    on = render(1.0)
    assert torch.isfinite(on).all() and not torch.equal(on, rows[0].neutral)
    if formulation == JOINT2:
        (split / "adapter.pt.export-v2.json").unlink()
        with pytest.raises(FileNotFoundError, match="export-v2"):
            render(1.0)
        raw["host"]["product_sources"] = native._V181_WORKER
        del raw["export_policy"]
        artifact = tmp_path / "pre-delivery.pt"
        torch.save(raw, artifact)
        assert torch.equal(render(1.0), on)


def test_archived_worker_sources_replay_only_cycle28_raws():
    archived = native._ARCHIVED_SOURCES[-1]
    assert native._replay_source_matches(archived, CYCLE28)
    assert not native._replay_source_matches(archived, JOINT2)
    assert native._replay_source_matches(native._product_sources(), JOINT2)
    assert native._replay_source_matches(native._V181_WORKER, JOINT2)
    assert not native._replay_source_matches({**native._V181_WORKER, "engine.py": "0"*64}, JOINT2)


def test_fit_defaults_to_joint2_and_rejects_other_stamps(tmp_path):
    import inspect
    assert inspect.signature(native.fit).parameters["formulation"].default == JOINT2
    with pytest.raises(ValueError, match="joint2 stamp"):
        native.fit(None, engine_python=sys.executable, options={}, cache=None, cache_sha256=None,
                   output=tmp_path, steps=1, formulation="particle-joint-1600-v1")
