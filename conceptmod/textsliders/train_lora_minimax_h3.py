#!/usr/bin/env python3
"""Opt-in MiniMax-H3 concept-slider trainer (UNI on packed velocity).

Default Music 3 trainers are unchanged (``--lm_target v9`` / ``--pole_mode hidden``).

Live card: ``MiniMaxAI/MiniMax-H3`` variant FL2VA, workflow t2va.
LoRA-up defaults to ``N(0, 0.02)`` so UNI is not the zero-adapter identity.
After train (or ``--steps 0 --load_h3_lora``) writes t2va mp4s under
``save_dir/samples/``. ``--dummy`` is the CI / CPU path: no Hub, no GPU,
no MiniMax-H3 weights.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock
import torch
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from conceptmod.textsliders.minimax_h3_backend import (
    DEFAULT_LORA_UP_INIT_STD,
    DEFAULT_MODEL,
    DEFAULT_SAMPLE_DURATION,
    DEFAULT_TASK_INDEX,
    DEFAULT_VARIANT,
    DEFAULT_WORKFLOW,
    FREEZE_LIST,
    H3_FPS,
    HOSTED_NOT_IN_WEIGHTS,
    LORA_ATTN_CLASS,
    LORA_LINEAR_NAMES,
    REF2VA_TASK_INDEX,
    MiniMaxH3Backend,
    h3_canvas_hw,
    h3_num_frames,
    h3_pack_feature_dim,
)
from conceptmod.textsliders.minimax_h3_legacy_source import prepare_h3_source
from conceptmod.textsliders.minimax_h3_uni import (
    DEFAULT_HOLD_MODE,
    HOLD_MODES,
    concept_token_ids,
    minimax_h3_minus_canary,
    minimax_h3_uni_total_loss,
    pin_unused_attributes,
    unused_hold_mask,
    unused_token_ids,
    velocity_pair,
)

DEFAULT_PROMPTS = Path(__file__).resolve().parent / "data" / "prompts-minimax-h3.yaml"
DEFAULT_CONFIG = Path(__file__).resolve().parent / "data" / "config-minimax-h3.yaml"
FIT_SCHEMA = "minimax-h3-legacy-fit-v1"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Opt-in MiniMax-H3 UNI t2va slider trainer",
        epilog="Use replay-samples FIT_JSON to publish a saved fit without training again.",
    )
    p.add_argument("--name", type=str, default="age-minimax-h3-uni")
    p.add_argument("--model_id", type=str, default=DEFAULT_MODEL)
    p.add_argument("--variant", type=str, default=DEFAULT_VARIANT, choices=["FL2VA", "Ref2VA"])
    p.add_argument(
        "--workflow",
        type=str,
        default=DEFAULT_WORKFLOW,
        choices=["t2va", "fl2va", "ref2va"],
        help="Default t2va. Ref2VA / ref2va is a later path, not the default.",
    )
    p.add_argument("--prompts_file", type=str, default=str(DEFAULT_PROMPTS))
    p.add_argument("--config_file", type=str, default=str(DEFAULT_CONFIG))
    p.add_argument(
        "--attributes",
        type=str,
        default="",
        help="comma-separated unused attributes pinned on both poles",
    )
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=8.0)
    p.add_argument(
        "--lora_up_init_std",
        type=float,
        default=DEFAULT_LORA_UP_INIT_STD,
        help=(
            "N(0, std) on LoRA-up (default 0.02). Zero-init is UNI identity: "
            "scale-1 vs scale-0 gap is 0 and loss stays 0.0000 (live B300 "
            "rank8 × 800). Pass 0 to restore zeros for ablation."
        ),
    )
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument(
        "--encoder_device",
        type=str,
        default=None,
        help=(
            "Optional second GPU for Qwen3-VL-32B. Transformer + VAEs stay on "
            "--device. Unset = single-device pipe.to (B200/B300)."
        ),
    )
    p.add_argument("--short_side", type=int, default=768)
    p.add_argument("--guidance", type=float, default=0.0, help="CFG-distilled: stay 0")
    p.add_argument("--hold_weight", type=float, default=1.0)
    p.add_argument(
        "--hold_mode",
        type=str,
        default=DEFAULT_HOLD_MODE,
        choices=list(HOLD_MODES),
        help=(
            "Token hold. non_concept (default): pin every plus token that "
            "is not a concept word (ids in plus but not in neu) to the "
            "matching encode(neu) row — Music 3 lyric-hold analog. "
            "attributes: old v1/v2 leak — only yaml unused attributes "
            "(male/female); shared subject tokens stay free and Omni LoRA "
            "rewrites identity (clothes/props/vase)."
        ),
    )
    p.add_argument("--save_dir", type=str, default=None)
    p.add_argument(
        "--load_h3_lora",
        type=str,
        default=None,
        help="Dir or .safetensors with custom lora_h3-* keys (not PEFT)",
    )
    p.add_argument(
        "--no_sample",
        action="store_true",
        help="Skip t2va clips after train / load",
    )
    p.add_argument(
        "--sample_scales",
        type=str,
        default="0,1",
        help="LoRA scales for t2va clips, comma-separated (default 0,1; add 0.5)",
    )
    p.add_argument(
        "--sample_duration",
        type=float,
        default=DEFAULT_SAMPLE_DURATION,
        help="Seconds of t2va (default 5; H3 snaps to 17n+5 frames, min ~5s)",
    )
    p.add_argument(
        "--sample_fps",
        type=float,
        default=H3_FPS,
        help="Output fps (H3 clock is 24)",
    )
    p.add_argument(
        "--sample_short_side",
        type=int,
        default=None,
        help="Sample canvas short side (default: --short_side, 768 → 1344x768)",
    )
    p.add_argument(
        "--sample_max_rows",
        type=int,
        default=None,
        help="Cap unique yaml targets sampled (default: all)",
    )
    p.add_argument("--sample_seed", type=int, default=None)
    p.add_argument(
        "--dummy",
        action="store_true",
        help="CPU mock packed sequence; no Hub, no GPU, no MiniMax-H3 weights",
    )
    p.add_argument(
        "--diag",
        action="store_true",
        help=(
            "Lighting-gap vs identity-leak diagnostic only (no train). "
            "Same as conceptmod/textsliders/diag_minimax_h3_uni.py. "
            "Writes {name}_diag.json under --save_dir."
        ),
    )
    return p.parse_args(argv)


def load_slider_rows(prompts_file: str, cli_attributes: str) -> list[dict]:
    raw = yaml.safe_load(Path(prompts_file).read_text()) or []
    if isinstance(raw, dict):
        raw = raw.get("prompts") or raw.get("rows") or [raw]
    rows = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        pos = str(item.get("positive") or item.get("target") or "")
        neu = str(item.get("neutral") or item.get("target") or "")
        attrs = item.get("attributes") or []
        if isinstance(attrs, str):
            attrs = [a.strip() for a in attrs.split(",") if a.strip()]
        if cli_attributes:
            attrs = list(attrs) + [a.strip() for a in cli_attributes.split(",") if a.strip()]
        seen: set[str] = set()
        uniq = []
        for a in attrs:
            key = a.lower()
            if key not in seen:
                seen.add(key)
                uniq.append(a)
        for pos_p, neu_p in pin_unused_attributes(pos, neu, uniq):
            rows.append({
                "positive": pos_p,
                "neutral": neu_p,
                "unconditional": str(item.get("unconditional") or item.get("negative") or ""),
                "target": str(item.get("target") or neu),
                "attributes": uniq,
            })
    if not rows:
        raise ValueError(f"no slider rows in {prompts_file}")
    return rows


def parse_sample_scales(text: str) -> list[float]:
    scales = [float(x) for x in str(text).split(",") if str(x).strip()]
    if not scales:
        raise ValueError(" --sample_scales is empty")
    if not all(math.isfinite(scale) for scale in scales):
        raise ValueError("--sample_scales must contain only finite values")
    if len(set(scales)) != len(scales):
        raise ValueError("--sample_scales must be distinct")
    return scales


def sample_prompts_from_rows(rows: list[dict], max_rows: int | None = None) -> list[str]:
    """Unique yaml ``target`` (subject, no plus lighting) for the scale grid.

    This is the neu subject, not the plus caption. Plus-oracle clips
    (plus lighting at scale 0 as a side-by-side reference) are not
    emitted here.
    """
    seen: list[str] = []
    for row in rows:
        target = str(row.get("target") or row.get("neutral") or "").strip()
        if target and target not in seen:
            seen.append(target)
    if max_rows is not None:
        seen = seen[: max(0, int(max_rows))]
    if not seen:
        raise ValueError("no sample prompts in slider rows")
    return seen


def build_backend(args: argparse.Namespace) -> MiniMaxH3Backend:
    encoder_device = getattr(args, "encoder_device", None)
    if args.dummy:
        return MiniMaxH3Backend(
            device="cpu",
            encoder_device=None,
            model_id=args.model_id,
            variant=args.variant,
            workflow=args.workflow,
            short_side=min(int(args.short_side), 32),
            lora_rank=args.rank,
            lora_alpha=args.alpha,
            lora_up_init_std=float(getattr(args, "lora_up_init_std", DEFAULT_LORA_UP_INIT_STD)),
            dummy=True,
        )
    return MiniMaxH3Backend(
        device=args.device,
        encoder_device=encoder_device,
        model_id=args.model_id,
        variant=args.variant,
        workflow=args.workflow,
        short_side=args.short_side,
        lora_rank=args.rank,
        lora_alpha=args.alpha,
        lora_up_init_std=float(getattr(args, "lora_up_init_std", DEFAULT_LORA_UP_INIT_STD)),
        dummy=False,
    )


@torch.no_grad()
def _canary(backend: MiniMaxH3Backend, packed_uncond, packed_neu) -> float:
    pred = backend.forward_velocity(packed_neu, scale=-1.0)
    tgt = backend.forward_velocity(packed_uncond, scale=0.0)
    return float(minimax_h3_minus_canary(
        velocity_pair(pred.sample, pred.audio_sample),
        velocity_pair(tgt.sample, tgt.audio_sample),
    ).item())


def _slug(text: str) -> str:
    cleaned = "".join(ch if ch.isalnum() else "-" for ch in str(text).lower())
    return "-".join(part for part in cleaned.split("-") if part)[:48] or "prompt"


def write_h3_sample_mp4(
    path: Path,
    frames,
    *,
    fps: float,
    dummy: bool = False,
    audio=None,
    sampling_rate=None,
) -> None:
    """Publish a complete live encode or the explicitly requested dummy fixture."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if dummy:
        header = b"\x00\x00\x00\x18ftypisom\x00\x00\x00\x00isomiso2"
        path.write_bytes(header + _frames_payload(frames))
        return
    if frames is None or (isinstance(frames, (list, tuple)) and not frames):
        raise ValueError("Live H3 generation returned no video frames")
    from diffusers.utils.export_utils import encode_video

    with TemporaryDirectory(dir=path.parent) as staging:
        encoded = Path(staging) / path.name
        encode_video(
            frames, fps=float(fps), output_path=str(encoded), audio=audio,
            audio_sample_rate=sampling_rate,
        )
        if not encoded.is_file() or not encoded.stat().st_size:
            raise RuntimeError("Live H3 video encoder produced no MP4")
        encoded.replace(path)


def _frames_payload(frames) -> bytes:
    if frames is None:
        return b"dummy-t2va"
    video = frames
    if isinstance(frames, (list, tuple)):
        video = frames[0] if frames else None
    if video is None:
        return b"dummy-t2va"
    if hasattr(video, "detach"):
        video = video.detach().cpu().contiguous().numpy()
    try:
        return bytes(memoryview(video.reshape(-1)[:4096])) + str(getattr(video, "shape", "")).encode()
    except Exception:
        return str(video).encode()[:4096]


def emit_h3_samples(
    backend: MiniMaxH3Backend,
    args: argparse.Namespace,
    save_dir: Path,
    rows: list[dict],
) -> list[dict]:
    """Publish a grid only after generating and encoding every requested case."""
    out_dir = Path(save_dir) / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir) as temporary:
        staged = Path(temporary)
        records = _render_h3_grid(backend, staged, _sample_request(args, rows))
        with FileLock(Path(save_dir) / ".publish.lock"):
            _publish_grid(staged, out_dir, records)
    print(f"wrote {len(records)} t2va clips under {out_dir}")
    return records


def _sample_request(args, rows):
    scales = parse_sample_scales(getattr(args, "sample_scales", "0,1"))
    prompts = sample_prompts_from_rows(rows, getattr(args, "sample_max_rows", None))
    duration = float(getattr(args, "sample_duration", DEFAULT_SAMPLE_DURATION))
    fps = float(getattr(args, "sample_fps", H3_FPS))
    short_side = int(getattr(args, "sample_short_side", None) or args.short_side)
    sample_seed = getattr(args, "sample_seed", None)
    seed = int(args.seed if sample_seed is None else sample_seed)
    height, width = h3_canvas_hw(short_side)
    live_frames = h3_num_frames(duration, fps)
    return {
        "dummy": bool(args.dummy),
        "seed": seed,
        "scales": scales,
        "prompts": prompts,
        "guidance": 0.0,
        "duration": duration,
        "fps": fps,
        "num_frames": 2 if args.dummy else live_frames,
        "short_side": short_side,
        "height": 8 if args.dummy else height,
        "width": 8 if args.dummy else width,
    }


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _render_h3_grid(backend, out_dir, request, *, fit_binding=None):
    scales, prompts = request["scales"], request["prompts"]
    dummy, seed = request["dummy"], request["seed"]
    duration, fps, short_side = request["duration"], request["fps"], request["short_side"]
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    slug_counts = Counter(_slug(prompt) for prompt in prompts)
    for index, prompt in enumerate(prompts):
        slug = _slug(prompt)
        if slug_counts[slug] > 1:
            slug = f"{slug}__{index}"
        for scale in scales:
            result = backend.generate_t2va(
                prompt,
                scale=float(scale),
                num_frames=None if dummy else request["num_frames"],
                duration=duration,
                fps=fps,
                short_side=short_side,
                seed=seed,
            )
            videos = result.get("videos")
            frames = videos[0] if isinstance(videos, (list, tuple)) and videos else videos
            scale_tag = f"{scale:g}"
            if float(scale_tag) != scale:
                scale_tag = repr(scale)
            name = f"final_{slug}_scale{scale_tag.replace('-', 'm')}.mp4"
            path = out_dir / name
            audio = result.get("audio")
            if isinstance(audio, (list, tuple)):
                audio = audio[0] if audio else None
            if isinstance(audio, torch.Tensor) and audio.ndim == 3 and audio.shape[0] == 1:
                # The native decoder returns (batch, stereo channels, samples).
                audio = audio[0]
            if not (isinstance(audio, torch.Tensor) and audio.ndim == 2
                    and audio.shape[0] == 2 and audio.shape[1] > 0):
                raise ValueError("H3 t2va generation requires a stereo soundtrack")
            write_h3_sample_mp4(
                path,
                frames,
                fps=fps,
                dummy=dummy,
                audio=audio,
                sampling_rate=result.get("sampling_rate"),
            )
            records.append({
                "prompt": prompt,
                "scale": float(scale),
                "path": path.name,
                "sha256": _sha256(path),
                "seed": seed,
                "guidance": 0.0,
                "duration": duration,
                "fps": fps,
                "num_frames": int(result.get("num_frames") or request["num_frames"]),
                "height": int(result.get("height") or request["height"]),
                "width": int(result.get("width") or request["width"]),
                "short_side": short_side,
                "dummy": dummy,
            })
    payload = dict(request, samples=records)
    if fit_binding is not None:
        payload.update(fit_binding)
    (out_dir / "final_meta.json").write_text(json.dumps(payload, indent=2))
    return records


def _publish_grid(staged, out_dir, records):
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "final_meta.json"
    # A reader can trust the manifest only after the whole grid was installed.
    manifest.unlink(missing_ok=True)
    for record in records:
        name = record["path"]
        (staged / name).replace(out_dir / name)
    (staged / manifest.name).replace(manifest)


def _retain_fit(save_dir, backend, sidecar, sample_request, base_source):
    checkpoints = save_dir / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    model_id = sidecar["model_id"]
    if Path(model_id).is_dir():
        model_id = str(Path(model_id).resolve())
    with TemporaryDirectory(dir=checkpoints) as temporary:
        staged = Path(temporary)
        backend.save_trained(str(staged / "adapter"))
        weights = staged / "adapter.safetensors"
        fit = dict(
            schema=FIT_SCHEMA, training=sidecar, samples=sample_request,
            model_id=model_id, weights_sha256=_sha256(weights),
        )
        if base_source is not None:
            fit["base_source"] = base_source
        manifest = json.dumps(fit, sort_keys=True, indent=2).encode() + b"\n"
        (staged / "fit.json").write_bytes(manifest)
        checkpoint = checkpoints / hashlib.sha256(manifest).hexdigest()
        with FileLock(save_dir / ".publish.lock"):
            if not checkpoint.exists():
                staged.rename(checkpoint)
        fit_path = checkpoint / "fit.json"
    print(f"saved fit {fit_path}")
    return fit_path


def _read_fit(fit_path):
    manifest = fit_path.read_bytes()
    fit = json.loads(manifest)
    if (not isinstance(fit, dict) or fit.get("schema") != FIT_SCHEMA
            or hashlib.sha256(manifest).hexdigest() != fit_path.parent.name):
        raise ValueError("saved fit manifest differs from its checkpoint identity")
    return fit


def _grid_uses_adapter(manifest, target):
    if not manifest.is_file():
        return False
    try:
        recorded = json.loads(manifest.read_text()).get("adapter")
    except (json.JSONDecodeError, AttributeError):
        recorded = None
    if not isinstance(recorded, dict):
        # A legacy grid has no adapter pin. Replacing the prior fit
        # invalidates its publication marker.
        return target.is_file()
    return recorded.get("path") == target.name


def _publish_fit(fit_path, save_dir, *, backend=None, device=None, encoder_device=None):
    fit = _read_fit(fit_path)
    sidecar = fit["training"].copy()
    name = sidecar["name"]
    if not name or Path(name).name != name or name == "..":
        raise ValueError("H3 run name must be a file name")
    save_dir.mkdir(parents=True, exist_ok=True)
    target = save_dir / f"{name}_lora.safetensors"
    metadata = save_dir / f"{name}_last.json"
    samples = save_dir / "samples"
    manifest = samples / "final_meta.json"
    adapter = dict(path=target.name, sha256=fit["weights_sha256"])
    fit_binding = dict(adapter=adapter, fit_sha256=fit_path.parent.name)
    request, base_source = fit["samples"], fit.get("base_source")
    if base_source is not None:
        fit_binding["base_source"] = {
            key: base_source[key] for key in ("kind", "model", "revision") if key in base_source
        }
    elif request is not None and not request["dummy"]:
        fit_binding["base_source"] = {"kind": "legacy-unverified"}
    sidecar.update(fit_binding)
    sidecar["fit_checkpoint"] = os.path.relpath(fit_path, save_dir)

    with TemporaryDirectory(dir=save_dir) as temporary:
        staged = Path(temporary)
        weights = staged / target.name
        shutil.copyfile(fit_path.with_name("adapter.safetensors"), weights)
        if _sha256(weights) != adapter["sha256"]:
            raise ValueError("saved H3 adapter differs from its fit checkpoint checksum")
        if request is not None:
            if backend is None:
                args = argparse.Namespace(**fit["training"])
                args.model_id = fit["model_id"]
                if base_source is not None:
                    args.model_id, _ = prepare_h3_source(args.model_id, args.workflow, base_source)
                elif not args.dummy:
                    print("saved fit has no base-model checksum; using its recorded model identifier")
                args.device = device or args.device
                args.encoder_device = encoder_device or args.encoder_device
                torch.manual_seed(int(args.seed))
                backend = build_backend(args)
            backend.load_trained(str(weights))
            staged_samples = staged / "samples"
            records = _render_h3_grid(backend, staged_samples, request, fit_binding=fit_binding)
            sidecar["sample_grid"] = {
                **{key: request[key] for key in ("scales", "guidance", "duration", "fps", "num_frames", "short_side")},
                "method": "t2va_lora_h3",
                "n": len(records),
                "sha256": _sha256(staged_samples / manifest.name),
            }
        (staged / metadata.name).write_text(json.dumps(sidecar, indent=2))
        with FileLock(save_dir / ".publish.lock"):
            # Install the two discovery markers only after their payloads.
            metadata.unlink(missing_ok=True)
            if request is not None or _grid_uses_adapter(manifest, target):
                manifest.unlink(missing_ok=True)
            weights.replace(target)
            if request is not None:
                _publish_grid(staged_samples, samples, records)
            (staged / metadata.name).replace(metadata)
    print(f"wrote {metadata}")
    return sidecar


def train(args: argparse.Namespace, backend: MiniMaxH3Backend | None = None) -> dict:
    if not args.name or Path(args.name).name != args.name or args.name == "..":
        raise ValueError("H3 run name must be a file name")
    if float(args.guidance) != 0.0:
        print(
            f"warning: MiniMax-H3 is CFG-distilled; live generate uses guidance 0 "
            f"(got --guidance {args.guidance}). Trainer still runs one forward pass."
        )
    rows = load_slider_rows(args.prompts_file, args.attributes)
    sample_request = None if getattr(args, "no_sample", False) else _sample_request(args, rows)
    base_source = None
    if backend is None:
        runtime_args = args
        if sample_request is not None and not args.dummy:
            model, base_source = prepare_h3_source(args.model_id, args.workflow)
            runtime_args = argparse.Namespace(**dict(vars(args), model_id=model))
        torch.manual_seed(int(args.seed))
        backend = build_backend(runtime_args)
    loaded_lora = None
    if getattr(args, "load_h3_lora", None):
        loaded_lora = backend.load_trained(args.load_h3_lora)
        print(f"loaded lora_h3 weights from {loaded_lora}")
    tokenizer = backend.tokenizer
    params = backend.trainable_parameters()
    # Dummy UNI is identity-plus-offset; SGD on that MSE is monotone. Live uses Adam.
    opt = None
    if int(args.steps) > 0:
        if args.dummy:
            opt = torch.optim.SGD(params, lr=float(args.lr))
        else:
            opt = torch.optim.Adam(params, lr=float(args.lr))
    torch.manual_seed(int(args.seed))

    history = []
    # Dummy smoke keeps one packed noise so UNI identity is comparable step-to-step.
    dummy_video = dummy_audio = None
    if args.dummy:
        g = torch.Generator().manual_seed(int(args.seed))
        dummy_video = torch.randn(
            1, 2, h3_pack_feature_dim(backend.transformer, kind="video"), generator=g,
        )
        dummy_audio = torch.randn(
            1, 2, h3_pack_feature_dim(backend.transformer, kind="audio"), generator=g,
        )
    for step in range(int(args.steps)):
        row = rows[step % len(rows)]
        plus_enc = backend.encode_text(row["positive"], frozen=True)
        neu_enc = backend.encode_text(row["neutral"], frozen=True)
        uncond_enc = backend.encode_text(row.get("unconditional") or row["neutral"], frozen=True)
        concept = concept_token_ids(tokenizer, row["positive"], row["neutral"])
        unused = unused_token_ids(tokenizer, row["attributes"])
        hold_mask = unused_hold_mask(
            plus_enc.token_ids,
            unused,
            concept,
            hold_mode=getattr(args, "hold_mode", DEFAULT_HOLD_MODE),
        )

        packed_plus = backend.pack_t2va(
            plus_enc,
            video_latents=dummy_video,
            audio_latents=dummy_audio,
            hold_neu=neu_enc,
            hold_mask=hold_mask,
        )
        packed_neu = backend.pack_t2va(
            neu_enc,
            video_latents=packed_plus.hidden_states.detach(),
            audio_latents=packed_plus.audio_hidden_states.detach(),
        )
        packed_uncond = backend.pack_t2va(
            uncond_enc,
            video_latents=packed_plus.hidden_states.detach(),
            audio_latents=packed_plus.audio_hidden_states.detach(),
        )

        with torch.no_grad():
            tgt_plus_v = backend.forward_velocity(packed_plus, scale=0.0)
            tgt_zero_v = backend.forward_velocity(packed_neu, scale=0.0)
            tgt_plus = velocity_pair(tgt_plus_v.sample, tgt_plus_v.audio_sample)
            tgt_zero = velocity_pair(tgt_zero_v.sample, tgt_zero_v.audio_sample)

        pred_plus_v = backend.forward_velocity(packed_plus, scale=1.0)
        pred_zero_v = backend.forward_velocity(packed_neu, scale=0.0)
        pred_plus = velocity_pair(pred_plus_v.sample, pred_plus_v.audio_sample)
        pred_zero = velocity_pair(pred_zero_v.sample, pred_zero_v.audio_sample)

        loss = minimax_h3_uni_total_loss(
            pred_plus, tgt_plus, pred_zero, tgt_zero,
            packed_plus.encoder_hidden_states, neu_enc.embeds, hold_mask,
            hold_weight=float(args.hold_weight),
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        canary = _canary(backend, packed_uncond, packed_neu)
        rec = {
            "step": step,
            "loss": float(loss.detach().item()),
            "minus_canary": canary,
            "positive": row["positive"],
            "neutral": row["neutral"],
        }
        history.append(rec)
        if step == 0 or (step + 1) % 50 == 0 or step + 1 == int(args.steps):
            print(
                f"minimax-h3 uni step {step}: loss={rec['loss']:.4f} "
                f"minus_canary={canary:.4f} (not in loss)"
            )

    sidecar = {
        "name": args.name,
        "backend": "minimax_h3",
        "model_id": args.model_id,
        "resolved_model_id": DEFAULT_MODEL,
        "variant": args.variant,
        "workflow": args.workflow,
        "task_index": DEFAULT_TASK_INDEX if args.variant == "FL2VA" else REF2VA_TASK_INDEX,
        "stack": "omni_transformer_flow",
        "recipe": "minimax_h3_uni_velocity",
        "plus_neu": True,
        "minus_teacher": False,
        "minus_canary": True,
        "hold": (
            "non_concept_tokens_to_encode_neu"
            if str(getattr(args, "hold_mode", DEFAULT_HOLD_MODE)) == DEFAULT_HOLD_MODE
            else "unused_attribute_tokens_to_encode_neu"
        ),
        "hold_mode": str(getattr(args, "hold_mode", DEFAULT_HOLD_MODE)),
        "hold_weight": float(args.hold_weight),
        "hold_concept_words": False,
        "lora_only": True,
        "lora_host": LORA_ATTN_CLASS,
        "lora_linears": list(LORA_LINEAR_NAMES),
        "train_adaln": False,
        "velocity_teacher": "data_pointing",
        "velocity_contract": "x0 = x_t + sigma * v",
        "predict_v_faked": False,
        "cfg_distilled": True,
        "guidance": float(args.guidance),
        "short_side": int(args.short_side),
        "freeze": list(FREEZE_LIST),
        "hosted_not_in_weights": list(HOSTED_NOT_IN_WEIGHTS),
        "ref2va": "later path; default is FL2VA t2va",
        "rank": args.rank,
        "alpha": args.alpha,
        "lora_up_init_std": float(
            getattr(args, "lora_up_init_std", backend.lora_up_init_std)
        ),
        "lr": args.lr,
        "steps": args.steps,
        "seed": args.seed,
        "device": args.device if not args.dummy else "cpu",
        "encoder_device": (
            None if args.dummy else getattr(args, "encoder_device", None)
        ),
        "load_h3_lora": loaded_lora,
        "dummy": bool(args.dummy),
        "first_loss": history[0]["loss"] if history else None,
        "last_loss": history[-1]["loss"] if history else None,
        "history": history[-8:],
    }
    save_dir = Path(args.save_dir or f"models/{args.name}")
    fit_path = _retain_fit(save_dir, backend, sidecar, sample_request, base_source)
    return _publish_fit(fit_path, save_dir, backend=backend)


def main(argv: list[str] | None = None) -> dict:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["replay-samples"]:
        parser = argparse.ArgumentParser(
            prog=f"{Path(sys.argv[0]).name} replay-samples",
            description="Publish or replay a committed H3 fit without training.",
        )
        parser.add_argument("fit", type=Path)
        parser.add_argument("--save_dir", type=Path)
        parser.add_argument("--device")
        parser.add_argument("--encoder_device")
        replay = parser.parse_args(argv[1:])
        fit_path = replay.fit.resolve()
        save_dir = replay.save_dir
        if save_dir is None:
            if fit_path.parent.parent.name != "checkpoints":
                parser.error("use --save_dir for a fit outside its original checkpoints directory")
            save_dir = fit_path.parents[2]
        return _publish_fit(fit_path, save_dir, device=replay.device, encoder_device=replay.encoder_device)
    args = parse_args(argv)
    if getattr(args, "diag", False):
        from conceptmod.textsliders.diag_minimax_h3_uni import run_diag

        return run_diag(args)
    return train(args)


if __name__ == "__main__":
    main()
