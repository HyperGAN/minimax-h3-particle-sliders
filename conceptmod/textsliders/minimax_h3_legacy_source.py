"""Bind the legacy UNI panel to locally loaded model and component bytes."""

import hashlib
from pathlib import Path
import re


_INDICES = ("modular_model_index.json", "model_index.json", "modular_config.json")


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _components(model, workflow, **kwargs):
    from diffusers import ModularPipeline

    pipe = ModularPipeline.from_pretrained(model, workflow=workflow, **kwargs)
    return {name: pipe.get_component_spec(name) for name in sorted(pipe.pretrained_component_names)}


def _subfolder(spec):
    folder = Path(spec.subfolder or "")
    if folder.is_absolute() or ".." in folder.parts:
        raise ValueError(f"cannot verify the H3 component subfolder {folder}")
    return folder


def _cached_snapshot(model, workflow, revision):
    from huggingface_hub import snapshot_download

    specs = _components(model, workflow, revision=revision)
    patterns = list(_INDICES)
    for name, spec in specs.items():
        if (str(spec.pretrained_model_name_or_path).lower() != model.lower()
                or spec.revision not in (None, revision)):
            raise ValueError(
                f"H3 component {name} has a separate source; supply a complete local pipeline snapshot"
            )
        patterns.append(str(_subfolder(spec) / "*"))
    root = Path(snapshot_download(model, revision=revision, allow_patterns=patterns))
    if root.name != revision:
        raise ValueError("the H3 snapshot does not match its requested Hub revision")
    return root


def _content_pin(root, workflow):
    indices = {name: _sha256(root / name) for name in _INDICES if (root / name).is_file()}
    if not indices:
        raise ValueError("the H3 snapshot has no local pipeline configuration")
    components = {}
    for name, spec in _components(str(root), workflow, local_files_only=True).items():
        source = Path(spec.pretrained_model_name_or_path or "")
        if not spec.pretrained_model_name_or_path or not source.is_dir():
            raise ValueError(f"H3 component {name} would load outside the verified local snapshot")
        source = source.resolve()
        folder = _subfolder(spec)
        directory = source / folder
        files = {}
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                files[path.relative_to(directory).as_posix()] = _sha256(path)
            elif path.is_symlink():
                raise ValueError(f"cannot verify the linked H3 component path {path}")
        if not files:
            raise ValueError(f"H3 component {name} has no local files")
        components[name] = dict(
            source=None if source == root else str(source),
            subfolder=folder.as_posix(), variant=spec.variant, revision=spec.revision, files=files,
        )
    if not components:
        raise ValueError("the H3 pipeline declares no verifiable pretrained components")
    return dict(indices=indices, components=components)


def prepare_h3_source(model, workflow, saved=None):
    """Return the exact local path the existing legacy loader will open."""
    if saved is not None and saved.get("kind") == "hub":
        revision = saved["revision"]
    elif Path(model).is_dir() and saved is None:
        revision = None
    elif saved is not None and saved.get("kind") == "local":
        revision = None
    else:
        from huggingface_hub import resolve_revision

        revision = str(resolve_revision(model))

    if revision is None:
        root = Path(model).resolve(strict=True)
        identity = dict(kind="local", model=str(root))
    else:
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("H3 requires a resolved Hub commit for sampled fits")
        root = _cached_snapshot(model, workflow, revision).resolve(strict=True)
        identity = dict(kind="hub", model=model, revision=revision)
    actual = dict(identity, workflow=workflow, **_content_pin(root, workflow))
    if saved is not None and actual != saved:
        raise ValueError("the H3 model or component bytes differ from the saved fit")
    return str(root), actual
