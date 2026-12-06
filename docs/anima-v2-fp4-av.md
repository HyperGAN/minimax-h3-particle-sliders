# Anima V2 on MiniMax H3 FP4 audiovisual responses

The fresh product command is `h3-fp4 train`. The existing original FP4 owner loads the 480p, five-second Pika H3 model, packed block-64 FP4 base and frozen Pika adapter. Cycle28 adds rank-16, width-96 branches sharing one 256×4 cloud to the native Q/K/V/O of all 50 transformer and two refiner blocks. The existing rank-8 HNDL branches stay at strength zero. Their original forward ownership, chunking and model checks continue to operate.

The shared engine uses ParticleGAN 0.16.2, unified_v17, sigma 0.15, response scale 1 and RAW weights. A single spectrally normalized width-128 pair encoder scores each real AV position against its own neutral. H3 supplies 96 features per video patch and 32 per stereo-audio row. The encoder pads the audio rows with constant zeros when evaluating the shared MLP, then averages over actual video and audio positions. The native response, generated noise and gradient keep every original coordinate.

## Run in the staged environments

The FP4 host pins Torch 2.9.1 and its original grouped-checkpoint operators. Install this product wheel without resolving new dependencies in the existing native FP4 environment. Install the same product revision with its `anima-v2` extra in a separate training environment. Both environments must be visible on the same host. The optimizer and critic run on CPU, while the original admitted process drives both native GPUs. A private local socket carries tensor values and exact response gradients. A native replay must reproduce the reported response before its gradient can be used.

The FP4 launcher's existing context factory must return the live, admitted `minimax_h3_fp4.runner.Runner`. The original runner owns device placement, memory admission and leases. Supply its real `module:factory` and a job file to the fresh trainer.

```sh
h3-fp4 train job.json --runner-factory my_launchers.h3:admitted_runner
```

```json
{
  "engine_python": "/opt/h3-pg0162/bin/python",
  "options": {
    "snapshot": "/models/original-pika-h3",
    "device": "cuda:0",
    "base_precision": "fp4",
    "conditioning": "/data/h3/conditioning.pt",
    "conditioning_sha256": "<original conditioning SHA-256>"
  },
  "cache": "/data/h3/paired-teachers.pt",
  "cache_sha256": "<original native teacher cache SHA-256>",
  "output": "/runs/h3-cycle28",
  "batch": 2,
  "steps": 256,
  "seed": 7
}
```

Use the original runner's `prepare_teachers` for a new matched teacher cache. The trainer verifies the supplied cache through the original provider. The job may specify `stop_after` and `resume` with the saved `training.pt` to continue at a fixed total budget. The latest completed step is saved atomically. The accompanying `adapter.pt` contains the RAW generator, its native layout and source identity. Existing PG 0.10.1 RAW and FULL files retain their original reader.

`h3-fp4 render-pair render.json --runner-factory my_launchers.h3:admitted_runner` replays matched OFF and ON and runs the native video and stereo decoders. The render job takes the original `options`, `artifact`, `prompt`, `seed`, `strength`, a new `output` directory and `core_directory` pointing at the installed training environment's `particle_sliders` package. The host verifies the two public cycle28 geometry sources before loading them. The controller and artifact contain no provider code or pretrained weights.

## Evidence

The CPU host used Torch 2.9.1 and the original PG 0.10.1 package. The isolated optimizer used Torch 2.13.0 CPU and PG 0.16.2 with the pinned modern core. A reduced random-weight native Diffusers MiniMaxH3Transformer3DModel with one refiner and one transformer block ran two CPU updates through the separate optimizer process. Both the video's and the audio's native outputs changed at unit strength. OFF reproduced the frozen model. FULL interruption and strict continuation reproduced every uninterrupted RAW tensor bit for bit. This fixture measures the paired training, gradient route and serialization. Fresh execution with the pretrained FP4 host, finished-media quality and the memory/time cost of this profile remain unmeasured.
