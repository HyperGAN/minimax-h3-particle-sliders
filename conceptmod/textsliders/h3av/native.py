"""Run the joint2 winner (fresh) or replay archived cycle28 on the owner's original resident FP4 H3 pipeline.

Call fit inside the original minimax_h3_fp4 Runner. Only the optimizer worker
uses the new core/PyTorch environment. The native host keeps its published
Torch 2.9 operators, quantized attention, Pika weights and lease ownership.
"""

import hashlib
import importlib
import math
import os
import socket
import subprocess
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch

from .bank import CYCLE28, JOINT2, Bank, pinned_geometry, sites
from .wire import Channel

NATIVE_SHA = "3039c0de53c703a3471edba8729f5df2a8c6cb80bcec894736ab7793022b2533"
_RECEIPT_SHA = "1a98470220ee42197d29764574cad5b2e811f9b201eee4d65229c15b28a0955d"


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

    if require_owner("before H3 paired opening") is not runner:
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
        check("H3 paired " + operation)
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
            winner = pinned_geometry(channel.receive()["core"], job["profile"])
            if winner.PG_VERSION != "0.18.1":
                raise ValueError("H3 fitting requires the ParticleGAN 0.18.1 engine")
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
    formulation=JOINT2,
):
    """Default fresh joint2 FP4 training, or strict continuation of a FULL of the named formulation.

    Resume an archived cycle28 FULL with ``formulation="anima-2b-v2"``.
    """
    if not Path(engine_python).is_file():
        raise ValueError(
            "Provide the Python executable with the installed joint2 training extra"
        )
    if formulation not in (JOINT2, CYCLE28):
        raise ValueError("H3 fitting uses the joint2 stamp or resumes an archived cycle28 FULL")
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
            "profile": formulation,
            "config": {
                "steps": steps,
                "batch": batch,
                "seed": seed,
                "recipe_overrides": rates,
            },
            "identity": identity,
            "groups": [
                hashlib.sha256(pair["neutral"].encode()).hexdigest()
                for pair in rows.identity()["metadata"]["prompts"]
            ],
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


# Earlier workers exported the same native response and cycle28 adapter geometry.
# Keep their full source sets for RAW replay; FULL still binds the original worker.
_V181_WORKER = {
    "native.py": "b7f25e3a393281c460d5aac55c0f12c5754914c99eb4588875ec782b16d91e2a",
    "bank.py": "6203855fbcbea106e9649777a2419e6e9b87e723a9a69271e83f0e58be65fb0b",
    "engine.py": "98cadf77fc74bd0a87b8048f4e55de46aa8cd50b78bd463d49cca6d60f932470",
    "wire.py": "db9cd83902df14855326fd1a4329c43f081d0a9b4311f40e3fdc3c629a83628d",
}
# 0.18.0 used the same v20 geometry, with the previous worker and engine pins.
_V180_WORKER = {
    "native.py": "b3ca04712d54e8f7ba8dceadc2e17c3f35714c602319badb7d14e00b7c926c39",
    "bank.py": "609e634a8c4d7ecd63276432549bc7e78db50273a0a5d30366d32dc26bf3f8d5",
    "engine.py": "98cadf77fc74bd0a87b8048f4e55de46aa8cd50b78bd463d49cca6d60f932470",
    "wire.py": "db9cd83902df14855326fd1a4329c43f081d0a9b4311f40e3fdc3c629a83628d"
}
_V17_JOINT2_WORKER = {
    "native.py": "451d187680d266fc4b4f016d36052492a4b0894e4562f3737f6cb7dbb7ddb6b0",
    "bank.py": "d1ae96ba9452eba4568429d0eb1624c1a297fb90c34bdd43dd5f51a44c14bcb9",
    "engine.py": "98cadf77fc74bd0a87b8048f4e55de46aa8cd50b78bd463d49cca6d60f932470",
    "wire.py": "db9cd83902df14855326fd1a4329c43f081d0a9b4311f40e3fdc3c629a83628d"
}
_ARCHIVED_SOURCES = (
    # 0.16.2 worker
    {
        "native.py": "3621bd27ac38c8e0c755d6ff40b1db048993b518421a87fb3ccacbffa866f0d7",
        "bank.py": "1ec8f42b8c41bd262c747ccd545a1eb1e7169ccbc12e9ee661f9f8f137a36a5d",
        "engine.py": "a6b6ff754e5f3b5c0c3027d965b4f49b79c978ab3685603cbf9f3a8aabadc19c",
        "wire.py": "db9cd83902df14855326fd1a4329c43f081d0a9b4311f40e3fdc3c629a83628d",
    },
    # ParticleGAN 0.17.0 cycle28 worker (b62cf7d), before the joint2 port
    {
        "native.py": "32575d78e50b5bc81eeae5cbd9142435b2d5f5ab83f1b738d55ebf4d47937127",
        "bank.py": "77bdf42b79088a92d4de4108b6c6037acd8d3532f3d241a28b7fbc8c60f0b9b6",
        "engine.py": "85310402545c8ca622ca4bf4f3a80594a22754ec14baf3ca2cd0d18f481b8372",
        "wire.py": "db9cd83902df14855326fd1a4329c43f081d0a9b4311f40e3fdc3c629a83628d",
    },
)
RAW_SCHEMAS = {"H3-FP4-joint2-RAW": JOINT2, "H3-FP4-anima-v2-RAW": CYCLE28}


def _replay_source_matches(sources, formulation=CYCLE28):
    if sources in (_product_sources(), _V181_WORKER, _V180_WORKER, _V17_JOINT2_WORKER):
        return True
    # Earlier workers only supported cycle28 RAWs.
    return formulation == CYCLE28 and sources in _ARCHIVED_SOURCES


@contextmanager
def _renderer(runner, artifact, core_directory, options):
    packet = torch.load(artifact, weights_only=True, map_location="cpu")
    formulation = RAW_SCHEMAS.get(packet.get("schema"))
    if formulation is None:
        raise ValueError(
            "Expected a joint2 or cycle28 H3 RAW; historical artifacts retain their original runner"
        )
    winner = pinned_geometry(core_directory, formulation)
    sources = packet["host"]["product_sources"]
    if "export_policy" in packet:
        # The admitted FP4 host retains its old Torch and core. Only load the
        # pinned, stdlib-only verifier beside the already checked geometry.
        verifier = Path(winner.__file__).with_name("export_receipt.py")
        if (formulation != JOINT2 or sources != _product_sources()
                or hashlib.sha256(verifier.read_bytes()).hexdigest() != _RECEIPT_SHA):
            raise ValueError("H3 delivery requires its original receipt verifier and worker")
        receipts = importlib.import_module(".export_receipt", winner.__package__)
        proof = receipts.verify_receipt(artifact)
        if packet["export_policy"] != proof["policy"] or packet["completed_steps"] != proof["completed_steps"]:
            raise ValueError("H3 delivery policy or step differs from its RAW")
    if sources == _V17_JOINT2_WORKER or sources in _ARCHIVED_SOURCES:
        # These workers emitted v17 on both 0.16.2 and 0.17.0. Their ORIGINAL
        # geometry modules take no version argument.
        expected = (winner.geometry(pg_version="0.17.0")
                    if winner.PG_VERSION in ("0.18.0", "0.18.1") else winner.geometry())
    elif sources == _V180_WORKER:
        if winner.PG_VERSION not in ("0.18.0", "0.18.1"):
            raise ValueError("H3 RAW requires Unified v20 geometry")
        expected = winner.geometry(pg_version="0.18.0")
    else:
        expected = winner.geometry()
    if packet.get("profile") != expected:
        raise ValueError("H3 RAW geometry differs from its recorded formulation")
    with runtime_scope(runner, options) as (runtime, modules, shape):
        identity = packet["host"]
        if (
            identity["runtime"] != runtime.identity
            or identity["sites"] != _description(modules)
            or identity["layout"] != _layout(shape)
            or not _replay_source_matches(identity["product_sources"], formulation)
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
            runner.check("before H3 paired denoise")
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
