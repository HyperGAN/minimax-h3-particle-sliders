"""CPU native AV positions, complete gradients and deterministic FULL continuation.

Runs the fresh joint2 profile and the archived cycle28 profile side by side.
"""

import os
from contextlib import contextmanager
from pathlib import Path
import socket
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

diffusers = pytest.importorskip("diffusers")
if not hasattr(diffusers, "MiniMaxH3Transformer3DModel"):
    pytest.skip(
        "The installed Diffusers has no MiniMax H3 transformer", allow_module_level=True
    )
MiniMaxH3Transformer3DModel = diffusers.MiniMaxH3Transformer3DModel
if "H3_CYCLE28_TEST_ENGINE" not in os.environ:
    pytest.importorskip("particle_sliders.anima_v2")
    pytest.importorskip("particle_sliders.joint2")

from conceptmod.textsliders.h3av.bank import CYCLE28, JOINT2, Bank, pinned_geometry, sites
from conceptmod.textsliders.h3av import native
from conceptmod.textsliders.h3av.native import _description, serve
from conceptmod.textsliders.h3av.wire import Channel


def model_and_rows():
    torch.manual_seed(11)
    model = (
        MiniMaxH3Transformer3DModel(
            num_attention_heads=2,
            attention_head_dim=8,
            hidden_size=16,
            num_layers=1,
            num_refiner_layers=1,
            ffn_dim=32,
            in_channels=4,
            audio_in_channels=2,
            patch_size=(1, 1, 1),
            text_dim=8,
            freq_dim=8,
            time_embed_hidden_dim=16,
            time_embed_dim=8,
            rope_freq_dim=1,
        )
        .requires_grad_(False)
        .eval()
    )
    rows = []

    def response(conditions):
        output = model(**conditions)
        return torch.cat(
            (output.sample.flatten(1), output.audio_sample.flatten(1)), dim=1
        )

    with torch.no_grad():
        for _ in range(2):
            prompt = {
                "hidden_states": torch.randn(1, 2, 4),
                "audio_hidden_states": torch.randn(1, 2, 2),
                "encoder_hidden_states": torch.randn(1, 2, 8),
                "timestep": torch.tensor([0.2, 0.4]),
                "timestep_indices": torch.tensor([0, 0, 0, 0, 1, 1]),
                "token_tags": torch.tensor([1, 1, 0, 0, 2, 2]),
                "position_ids": torch.zeros(6, 3),
                "text_indices": torch.tensor([0, 1]),
                "video_indices": torch.tensor([2, 3]),
                "audio_indices": torch.tensor([4, 5]),
            }
            target = response(
                dict(prompt, encoder_hidden_states=prompt["encoder_hidden_states"] + 2)
            )
            rows.append(
                SimpleNamespace(prompt=prompt, target=target, neutral=response(prompt))
            )
    return model, rows, response


SCHEMAS = {JOINT2: "H3-FP4-joint2", CYCLE28: "H3-FP4-anima-v2"}


@pytest.mark.parametrize("formulation", [JOINT2, CYCLE28])
def test_released_core_geometry_opens_raw_before_any_update(tmp_path, monkeypatch, formulation):
    from particle_sliders import anima_v2

    model, rows, response = model_and_rows()
    modules = sites(model)
    geometry_root = Path(anima_v2.__file__).parent
    profile = pinned_geometry(geometry_root, formulation)
    assert profile.PG_VERSION == "0.18.1"
    assert profile.PRESET == "unified_v20"
    base = rows[0].neutral
    runtime = SimpleNamespace(
        identity={"source": "reduced native H3"},
        device=torch.device("cpu"),
        render_latents=lambda prompt, **_: response(prompt),
    )
    layout = [2, 4, 2, 2]

    @contextmanager
    def fixture_runtime(*_):
        yield runtime, modules, layout

    monkeypatch.setattr(native, "runtime_scope", fixture_runtime)
    monkeypatch.setattr(native, "_layout", lambda shape: shape)
    artifact = tmp_path / "adapter.pt"
    site_description = _description(modules)
    torch.save({
        "schema": SCHEMAS[formulation] + "-RAW",
        "host": {"runtime": runtime.identity, "sites": site_description, "layout": layout,
                 "product_sources": native._product_sources()},
        "profile": profile.geometry(),
        "completed_steps": 0,
        "state": Bank(profile, site_description).state_dict(),
    }, artifact)
    actual = native.render_latents(
        None, artifact=artifact, core_directory=geometry_root, options={},
        prompt=rows[0].prompt, seed=0, strength=1.0,
    )
    torch.testing.assert_close(actual, base, rtol=0, atol=0)

    packet = torch.load(artifact, weights_only=True)
    packet["host"]["product_sources"] = native._V180_WORKER
    torch.save(packet, artifact)
    replay = native.render_latents(
        None, artifact=artifact, core_directory=geometry_root, options={},
        prompt=rows[0].prompt, seed=0, strength=1.0,
    )
    torch.testing.assert_close(replay, base, rtol=0, atol=0)
    assert not native._replay_source_matches(dict(native._V180_WORKER, **{"bank.py": "0" * 64}), formulation)

    packet["host"]["product_sources"] = native._V17_JOINT2_WORKER
    torch.save(packet, artifact)
    with pytest.raises(ValueError, match="geometry"):
        with native._renderer(None, artifact, geometry_root, {}):
            pass
    packet["profile"] = profile.geometry(pg_version="0.17.0")
    torch.save(packet, artifact)
    replay = native.render_latents(
        None, artifact=artifact, core_directory=geometry_root, options={},
        prompt=rows[0].prompt, seed=0, strength=1.0,
    )
    torch.testing.assert_close(replay, base, rtol=0, atol=0)


@pytest.mark.parametrize("formulation", [JOINT2, CYCLE28])
def test_two_process_native_step_resume_and_raw(tmp_path, formulation):
    torch.set_num_threads(1)
    model, rows, response = model_and_rows()
    modules = sites(model)
    assert len(modules) == 8
    identity = {
        "model": "reduced-random-MiniMax-H3",
        "sites": _description(modules),
        "layout": [2, 4, 2, 2],
    }
    config = {"seed": 9, "steps": 2, "batch": 2, "recipe_overrides": {}}

    def run(output, stop, resume=None):
        parent, child = socket.socketpair()
        with parent, child:
            engine_python = os.getenv("H3_CYCLE28_TEST_ENGINE", sys.executable)
            isolation = ["-I"] if "H3_CYCLE28_TEST_ENGINE" in os.environ else []
            process = subprocess.Popen(
                [
                    engine_python,
                    *isolation,
                    "-m",
                    "conceptmod.textsliders.h3av.engine",
                    "--fd",
                    str(child.fileno()),
                ],
                pass_fds=(child.fileno(),),
            )
            child.close()
            channel = Channel(parent)
            try:
                profile = pinned_geometry(channel.receive()["core"], formulation)
                bank = Bank(profile, identity["sites"])
                with bank.attach(modules), bank.scaled(1.0):
                    adapter = SimpleNamespace(
                        generated=lambda row: response(row.prompt)
                    )
                    steps = serve(
                        channel,
                        adapter,
                        bank,
                        rows,
                        {
                            "profile": formulation,
                            "config": config,
                            "identity": identity,
                            "pairs": [(r.target, r.neutral) for r in rows],
                            "groups": list(range(len(rows))),
                            "output": str(output),
                            "stop_after": stop,
                            "resume": str(resume) if resume else None,
                        },
                        check=lambda _: None,
                    )
                    assert steps == stop
                assert process.wait() == 0
                return profile
            finally:
                channel.close()
                if process.poll() is None:
                    process.terminate()
                    process.wait()

    whole, split = tmp_path / "whole", tmp_path / "split"
    profile = run(whole, 2)
    run(split, 1)
    run(split, 2, resume=split / "training.pt")
    full = torch.load(split / "training.pt", weights_only=True)
    assert full["game"]["config"]["pg_version"] == "0.18.1"
    assert (
        full["game"]["config"]["sigma"],
        full["game"]["config"]["response_scale"],
    ) == (0.15, 1.0)
    assert full["game"]["completed_steps"] == 2
    raw = torch.load(split / "adapter.pt", weights_only=True)
    uninterrupted = torch.load(whole / "adapter.pt", weights_only=True)
    assert raw["schema"] == SCHEMAS[formulation] + "-RAW"
    assert raw["profile"]["spectral_norm"] and raw["completed_steps"] == 2
    assert all(
        torch.equal(v, uninterrupted["state"][k]) for k, v in raw["state"].items()
    )
    bank = Bank(profile, identity["sites"])
    bank.load_state_dict(raw["state"])
    with bank.attach(modules):
        with torch.no_grad(), bank.scaled(1.0):
            on = response(rows[0].prompt)
        with torch.no_grad(), bank.scaled(0.0):
            off = response(rows[0].prompt)
    assert torch.equal(off, rows[0].neutral) and torch.isfinite(on).all()
    assert not torch.equal(on[:, :8], off[:, :8]) and not torch.equal(
        on[:, 8:], off[:, 8:]
    )
