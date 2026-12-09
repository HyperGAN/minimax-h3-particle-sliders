"""Run cycle28 on the owner's original resident FP4 H3 pipeline.

Call fit inside the original minimax_h3_fp4 Runner. Only the optimizer worker
uses the new core/PyTorch environment. The native host keeps its published
Torch 2.9 operators, quantized attention, Pika weights and lease ownership.
"""

import hashlib
import math
import os
import socket
import subprocess
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch

from .bank import Bank, pinned_geometry, sites
from .wire import Channel

NATIVE_SHA = "3039c0de53c703a3471edba8729f5df2a8c6cb80bcec894736ab7793022b2533"


def _description(modules):
    return [
        [name, module.in_features, module.out_features]
        for name, module in modules.items()
    ]


def _layout(shape):
    from minimax_h3_phase95.contracts import RELEASE

    packed = RELEASE["packed_geometry"]
    return [
        shape["video_rows"],
        packed["video_features"],
        shape["audio_rows"],
        packed["audio_features"],
    ]


@contextmanager
def runtime_scope(runner, options):
    from minimax_h3_fp4.ownership import require_owner

    if require_owner("before H3 cycle28 opening") is not runner:
        raise RuntimeError("The supplied runner does not own the original FP4 scope")
    from minimax_h3_fp4 import lifecycle, native

    if hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest() != NATIVE_SHA:
        raise RuntimeError("Expected the staged original MiniMax H3 FP4 provider")
    runner._empty()
    lifecycle.validate_options(options, training=False)
    lifecycle.validate_installed_core()
    runtime = lifecycle.open_runtime(options)
    try:
        modules = sites(runtime.transformer)
        if len(modules) != 208 or any(
            branch.multiplier != 0 for branch in runtime.network.loras
        ):
            raise ValueError(
                "Expected all 208 native projections with historical HNDL strength zero"
            )
        yield runtime, modules, lifecycle.SHAPE
    finally:
        runner.close_runtime(runtime)


class NativeView:
    """Retain the fixed bridge's old HNDL owner at zero throughout recomputation."""

    def __init__(self, runtime, bank):
        self._runtime, self.network = runtime, bank

    def __getattr__(self, name):
        return getattr(self._runtime, name)

    @contextmanager
    def scaled(self, strength):
        with self._runtime.scaled(0.0), self.network.scaled(strength):
            yield


def serve(channel, adapter, bank, rows, job, *, check):
    """Use complete native responses and genuine VJPs of the currently loaded G."""
    channel.send(job)
    recorded = {}
    while True:
        request = channel.receive()
        operation = request["operation"]
        if operation == "done":
            return request["completed_steps"]
        check("H3 cycle28 " + operation)
        if operation == "load":
            bank.load_state_dict(request["state"], strict=True)
            recorded.clear()
            channel.send({})
            continue
        index = request["index"]
        if type(index) is not int or not 0 <= index < len(rows):
            raise ValueError("Invalid native H3 training row")
        if operation == "forward":
            with torch.no_grad():
                result = adapter.generated(rows[index]).detach().cpu()
            recorded[index] = result
            channel.send({"response": result})
        elif operation == "vjp":
            with torch.enable_grad():
                result = adapter.generated(rows[index])
                if index not in recorded or not torch.equal(
                    result.detach().cpu(), recorded[index]
                ):
                    raise RuntimeError(
                        "Native gradient replay differs from its actual forwarded response"
                    )
                gradient = request["cotangent"]
                if gradient.shape != result.shape or not gradient.isfinite().all():
                    raise ValueError("Invalid native H3 response cotangent")
                values = torch.autograd.grad(
                    result, tuple(bank.parameters()), grad_outputs=gradient.to(result)
                )
            channel.send({"gradients": [value.detach().cpu() for value in values]})
        else:
            raise ValueError("Unknown private H3 worker operation")


def _fit(runner, runtime, modules, rows, shape, job, *, engine_python):
    from minimax_h3_fp4.response import ResponseAdapter

    parent, child = socket.socketpair()
    with parent, child:
        process = subprocess.Popen(
            [
                str(engine_python),
                "-I",
                "-m",
                "conceptmod.textsliders.h3av.engine",
                "--fd",
                str(child.fileno()),
            ],
            pass_fds=(child.fileno(),),
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        )
        child.close()
        channel = Channel(parent)
        try:
            winner = pinned_geometry(channel.receive()["core"])
            if winner.PG_VERSION != "0.17.0":
                raise ValueError("H3 fitting requires the ParticleGAN 0.17.0 engine")
            bank = Bank(winner, _description(modules), device=runtime.device)
            with ExitStack() as cleanup:
                cleanup.enter_context(bank.attach(modules))
                adapter = ResponseAdapter(
                    NativeView(runtime, bank),
                    tuple(shape["response_shape"]),
                    model_identity=runtime.identity,
                    checkpointing=True,
                )
                cleanup.callback(adapter.close)
                completed = serve(channel, adapter, bank, rows, job, check=runner.check)
            if process.wait() != 0:
                raise RuntimeError("The H3 ParticleGAN process exited unsuccessfully")
            return completed
        finally:
            channel.close()
            parent.close()
            if process.poll() is None:
                process.terminate()
                process.wait()


def fit(
    runner,
    *,
    engine_python,
    options,
    cache,
    cache_sha256,
    output,
    steps,
    batch=2,
    seed=7,
    resume=None,
    stop_after=None,
    lr=None,
    d_lr_mult=None,
    prior_lr_mult=None,
):
    """Default fresh FP4 training, or strict continuation of this profile's FULL."""
    if not Path(engine_python).is_file():
        raise ValueError(
            "Provide the Python executable with the installed Anima V2 training extra"
        )
    if type(steps) is not int or steps < 1 or type(batch) is not int or batch < 2:
        raise ValueError("Expected positive steps and batch of at least two")
    if stop_after is not None and (
        type(stop_after) is not int or not 1 <= stop_after <= steps
    ):
        raise ValueError("stop_after must be inside the fixed training budget")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Invalid training seed")
    rates = {
        k: v
        for k, v in (
            ("lr", lr),
            ("d_lr_mult", d_lr_mult),
            ("prior_lr_mult", prior_lr_mult),
        )
        if v is not None
    }
    if any(
        type(v) not in (int, float) or not math.isfinite(v) or v <= 0
        for v in rates.values()
    ):
        raise ValueError(
            "Learning rates and multipliers must be positive finite numbers"
        )
    with runtime_scope(runner, options) as (runtime, modules, shape):
        from minimax_h3_phase95.cache import CachedRows

        rows = CachedRows(cache, cache_sha256, runtime, shape)
        identity = {
            "runtime": runtime.identity,
            "sites": _description(modules),
            "layout": _layout(shape),
            "cache_sha256": cache_sha256,
            "model": "MiniMax-H3-FP4",
            "host_torch": str(torch.__version__),
            "product_sources": _product_sources(),
            "critic_positions": "one per native video patch / stereo audio row, shared zero-padded psi",
        }
        job = {
            "config": {
                "steps": steps,
                "batch": batch,
                "seed": seed,
                "recipe_overrides": rates,
            },
            "identity": identity,
            "pairs": [
                (row.target.detach().cpu(), row.neutral.detach().cpu()) for row in rows
            ],
            "output": str(Path(output).resolve()),
            "resume": str(Path(resume).resolve()) if resume else None,
            "stop_after": stop_after,
        }
        return _fit(
            runner, runtime, modules, rows, shape, job, engine_python=engine_python
        )


def _product_sources():
    root = Path(__file__).parent
    return {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in ("native.py", "bank.py", "engine.py", "wire.py")
    }


def _replay_source_matches(sources):
    # The 0.16.2 worker exported the same native response and adapter geometry.
    # Keep its full source set for RAW replay; FULL still binds the original worker.
    return sources == _product_sources() or sources == {
        "native.py": "3621bd27ac38c8e0c755d6ff40b1db048993b518421a87fb3ccacbffa866f0d7",
        "bank.py": "1ec8f42b8c41bd262c747ccd545a1eb1e7169ccbc12e9ee661f9f8f137a36a5d",
        "engine.py": "a6b6ff754e5f3b5c0c3027d965b4f49b79c978ab3685603cbf9f3a8aabadc19c",
        "wire.py": "db9cd83902df14855326fd1a4329c43f081d0a9b4311f40e3fdc3c629a83628d",
    }


@contextmanager
def _renderer(runner, artifact, core_directory, options):
    winner = pinned_geometry(core_directory)
    packet = torch.load(artifact, weights_only=True, map_location="cpu")
    if (
        packet.get("schema") != "H3-FP4-anima-v2-RAW"
        or packet.get("profile") != winner.geometry()
    ):
        raise ValueError(
            "Expected a cycle28 H3 RAW; historical artifacts retain their original runner"
        )
    with runtime_scope(runner, options) as (runtime, modules, shape):
        identity = packet["host"]
        if (
            identity["runtime"] != runtime.identity
            or identity["sites"] != _description(modules)
            or identity["layout"] != _layout(shape)
            or not _replay_source_matches(identity["product_sources"])
        ):
            raise ValueError(
                "H3 RAW differs from the original FP4 base, sites, layout or execution code"
            )
        bank = Bank(winner, identity["sites"], device=runtime.device)
        bank.load_state_dict(packet["state"], strict=True)
        with bank.attach(modules):
            yield runtime, bank


def render_latents(
    runner, *, artifact, core_directory, options, prompt, seed, strength
):
    """Replay both native modalities without constructing teachers, a critic or optimizers."""
    if not math.isfinite(strength):
        raise ValueError("Finite slider strength required")
    with (
        _renderer(runner, artifact, core_directory, options) as (runtime, bank),
        bank.scaled(strength),
        torch.no_grad(),
    ):
        return runtime.render_latents(prompt, strength=0.0, seed=seed)


def render_pair(
    runner,
    *,
    artifact,
    core_directory,
    options,
    prompt,
    seed,
    strength,
    output,
    decode_device="cuda:0",
):
    """Denoise at matched OFF/ON, release the resident DiT, then run both native decoders."""
    from minimax_h3_phase95.contracts import record
    from minimax_h3_phase95.journal import write_json
    from minimax_h3_phase95.render import validate_request, write_av
    from particle_sliders.lifecycle import atomic_save

    validate_request(prompt, strength, seed, "native_av_latents")
    if not strength or decode_device not in {"cuda:0", "cuda:1"}:
        raise ValueError(
            "Supply an ON strength and a device owned by the original runner"
        )
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    receipt = {
        "artifact": record(artifact),
        "prompt": prompt,
        "seed": seed,
        "results": {},
    }
    with _renderer(runner, artifact, core_directory, options) as (runtime, bank):
        for label, amount in (("OFF", 0.0), ("ON", strength)):
            runner.check("before H3 cycle28 denoise")
            with bank.scaled(amount), torch.no_grad():
                values = runtime.render_latents(prompt, strength=0.0, seed=seed)
            path = root / (label + "-latents.pt")
            atomic_save(path, values)
            receipt["results"][label] = {"strength": amount, "latent": record(path)}
            del values
    # Drop our own references, allowing the FP4 model to leave memory before decode.
    del runtime, bank
    for label, result in receipt["results"].items():
        descriptor = result["latent"]
        if record(descriptor["path"]) != descriptor:
            raise ValueError("Retained AV latents changed before native decode")
        latents = torch.load(descriptor["path"], map_location="cpu", weights_only=True)
        media = runner.decode_latents(
            options["snapshot"], latents, device=decode_device
        )
        write_av(media, root / label)
        result["media"] = record(root / label / "media.json")
        del latents, media
    write_json(root / "finished-AV.json", receipt)
    return receipt
