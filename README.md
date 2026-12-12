# MiniMax-H3 particle sliders

Fresh FP4 audiovisual training uses `h3-fp4 train` with the shared-core joint2 winner (`particle-joint2-r16-v1`, shared-net rank 16, plain joint2 critic); archived Anima V2 cycle28 RAWs still replay. The original resident FP4 provider owns the native model and decoders. See the [FP4 training setup and verification](docs/anima-v2-fp4-av.md).


**Memory (calculated):** public full BF16 AV default training: **2 GPUs, plan96 GiB each /80 GiB RAM**; sampling5s480p: **48/52 GiB**. Separate local FP4 cohort is documented independently. See [MEMORY.md](MEMORY.md) for the complete budgets and assumptions.





**Experimental source publication.** Synthetic/software CPU evidence only. Historical UNI and the guarded modern shared-session candidate stay separate. No native/GPU/media/quantized quality qualification is established; wide-vector admission still refuses.

See [PUBLICATION.md](PUBLICATION.md) for sanitation, lineage and current CPU/CI limits.


Standalone H3-family product extracted from reviewed
`HyperGAN/particle-sliders@fae34ef80f8ad0fbe02e5d9abc3c0e770798d5f7`.
Public source destination: `HyperGAN/minimax-h3-particle-sliders`.
Publication covers code only, not model weights, training admission or deployment. The original extraction preserved runtime modules, data and namespaces. The
modern shared candidate now deliberately adopts a new source cohort, described
below; legacy UNI, native model behavior and model identities stay unchanged.

There are two distinct lanes:

| Lane | Status |
| --- | --- |
| [Historical MiniMax-H3 UNI](docs/minimax-h3-slider.md) | Preserved supervised recipe and custom adapter format; not relabeled as shared GAN training. |
| [Pika H3 Flex native boundary](https://github.com/HyperGAN/minimax-h3-particle-sliders/blob/043f8c89ca6425f2f6eec05d24138572e3e19bc1/docs/pika-h3-flex.md) | Local pinned loader, fixed release adapter at 1 and independent slider; pretrained/GPU/media/quantized execution unqualified. |
| [Pika shared-session candidate](https://github.com/HyperGAN/minimax-h3-particle-sliders/blob/043f8c89ca6425f2f6eec05d24138572e3e19bc1/docs/pika-h3-flex-shared-session.md) | Actual installed shared PG lifecycle and HyperGAN/HNDL graphs; native wide-vector admission refuses before loading. |

This repository owns H3 loading, packing, adapters, graphs, configs and tests.
Generic lifecycle, ParticleGAN mathematics, checkpoint utilities and the verified
HyperGAN/HNDL builder stay in the installed shared library. No shared-core source,
weights, vendor environments, credentials or generated training outputs are copied.

## Isolated installation

Python >=3.11 is required. Install a built wheel in an isolated H3 environment.
The `native` extra records the exact reviewed Diffusers commit; its other
dependencies are compatibility ranges, not a complete reproducibility lock.
Native loading also verifies the pinned source hashes and local model manifests.

The optional `shared` lane uses core 0.18.0 at
`9700a8efb031fb0f52380578ab9a4ec8e9c1393a` and ParticleGAN 0.18.0. New synthetic shared sessions use its stock
Unified v20 recipe. The product declares HNDL 0.10.0 and HyperGAN at
`ea6e227fbe63b26b0129390d2589ea6ab1316ee7` directly. The installed core
closure is verified before forming a session. Older artifacts retain the
dependencies and source of their original cohort.

Installed commands are `h3-flex` (provenance/admission/gradient probe),
`h3-legacy-uni` and `h3-legacy-diag`. Their `--help` is safe and does not load
models. Shared sessions remain explicit Python API calls; no new training or
default backend registration is introduced.

```bash
h3-flex provenance
h3-legacy-uni --help
python -m pytest --import-mode=importlib tests
```

Before encoding, the legacy trainer saves the fitted adapter beside
`checkpoints/<digest>/fit.json`, which records the requested OFF/ON panel. If encoding or
publication is interrupted, finish the saved run with
`h3-legacy-uni replay-samples PATH/TO/fit.json`. The command verifies the saved
weights and reuses the original ordered prompts, strengths, seed and render
settings without fitting again. The adapter and sample manifests identify the
published files by SHA-256.

New sampled fits resolve a Hub model to one commit and use the local files for
its selected workflow. The fit records hashes for the pipeline configuration
and component files. Replay checks those hashes before loading the model.
Supply a complete local pipeline snapshot with `--model_id` for configurations
whose components are packaged separately. Earlier fits retain their saved
model identifier and mark its provenance as unverified on replay.

Use installed packages when testing; do not add another product checkout or an
umbrella `src` directory to `PYTHONPATH`. The package intentionally retains the
`conceptmod.textsliders` namespace for compatibility. Do not co-install another
distribution owning those same modules in this isolated environment.

## Extraction and qualification

[Extraction notes](docs/extraction.md) describe the explicit allowlist,
blob-level provenance, packaging changes and installed-artifact tests.
`conceptmod/textsliders/data/h3-extraction.json` records original paths and blobs.
The Pika docs and JSON receipts retained from the original head are historical
evidence; their old repository paths and test counts describe that source snapshot.
Current local extraction validation is recorded separately. The [shared-core
adoption note](docs/extraction.md#deliberate-shared-cohort-update) records the
subsequent candidate-only source change.

All software qualification uses tiny/synthetic CPU fixtures. The official
native response widths are 1,398,528 (480p) and 3,593,664 (768p), both refused
by the current official continuous-vector gate. GGUF is an unqualified inference
candidate, not a supported input or proven training path. Nothing here qualifies
pretrained loading, GPU fit, audiovisual quality, quantized training or deployment.

Code retains the original MIT attribution in LICENSE. Model weights and derivative
adapters retain the MiniMax H3 Community License and their original notices;
the code license does not relicense them. No model weights are included.

## Experimental native API

The separate [native profile and runner API](native/README.md) provides the
captured full AV backend, fresh initialization and exact FULL/RAW instructions.
Install the captured native runtime in a separate environment using its original
ParticleGAN 0.11.1 and Torch 2.9 pins. Fresh native training still requires a
qualified FP4 or smaller derivative. [Captured H3 AV source](https://github.com/HyperGAN/minimax-h3-particle-sliders/tree/23fdb2e828ad228d95c54dd572f0d3bf18eddc6c/native)

## Merge supervised FL2VA attention sliders

Install the `merge` extra. Historical H3 weight files omitted network alpha. Put one training alpha per active input in a JSON options file such as `{"source_alphas":[8,4]}`, then run

```sh
particle-slider-merge --model minimax-h3 --slider motion.safetensors 0.8 --slider style.safetensors -0.3 --options alphas.json --out mixed.safetensors
```

The receipt provides `runtime_options` containing the merged rank and alpha. Construct `MiniMaxH3Backend(**runtime_options, ...)` for the original FL2VA base, call `load_trained("mixed.safetensors")` and use the ordinary strength dial. Merged artifacts record their own alpha for future merges. Native Pika/H3 FP4 audiovisual rendering remains unqualified.
