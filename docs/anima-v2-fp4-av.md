# Joint2 (and archived Anima V2 cycle28) on MiniMax H3 FP4 audiovisual responses

The fresh product command is `h3-fp4 train`. The existing original FP4 owner loads the 480p, five-second Pika H3 model, packed block-64 FP4 base and frozen Pika adapter. Fresh fits use the shared-core joint2 winner, stamp `particle-joint2-r16-v1`: every native Q/K/V/O of all 50 transformer and two refiner blocks gets its own rank-16 down, router and zero-initialized up, and all of them route through ONE width-384 shared mixing net and one 256×4 particle bank, both owned by the bank module (alpha 8). The existing rank-8 HNDL branches stay at strength zero. Their original forward ownership, chunking and model checks continue to operate.

The shared engine uses ParticleGAN 0.18.1, unified_v20, sigma 0.15, response scale 1 and RAW weights. The plain joint2 critic (`JointComparatorCritic`; H3 has no memory channel) runs one spectrally normalized width-128 encoder over each real AV position's `[candidate, target, neutral]` triplet, mean-pools the positions and scores `0.5*(J(c,t,n)-J(t,c,n))`, exactly zero at the target. H3 supplies 96 features per video patch and 32 per stereo-audio row. The encoder pads the audio rows with constant zeros when evaluating the shared MLP, then averages over actual video and audio positions. The native response, generated noise and gradient keep every original coordinate.

## Run in the staged environments

The FP4 host pins Torch 2.9.1 and its original grouped-checkpoint operators. Install this product wheel without resolving new dependencies in the existing native FP4 environment. Install the same product revision with its `joint2` extra (the `anima-v2` extra is the same pin set) in a separate training environment. Both environments must be visible on the same host. The optimizer and critic run on CPU, while the original admitted process drives both native GPUs. A private local socket carries tensor values and exact response gradients. A native replay must reproduce the reported response before its gradient can be used.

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
  "output": "/runs/h3-joint2",
  "batch": 2,
  "steps": 256,
  "seed": 7
}
```

Use the original runner's `prepare_teachers` for a new matched teacher cache. The trainer verifies the supplied cache through the original provider. The job may specify `stop_after` and `resume` with the saved `training.pt` to continue at a fixed total budget. The latest completed step is saved atomically. The accompanying `adapter.pt` (schema `H3-FP4-joint2-RAW`) contains the RAW generator with its shared net and bank, its native layout and source identity. To continue an archived cycle28 FULL (`H3-FP4-anima-v2-FULL`), add `"formulation": "anima-2b-v2"` to the job; a FULL still binds the worker revision that wrote it. Existing PG 0.10.1 RAW and FULL files retain their original reader.

`h3-fp4 render-pair render.json --runner-factory my_launchers.h3:admitted_runner` replays matched OFF and ON and runs the native video and stereo decoders. The render job takes the original `options`, `artifact`, `prompt`, `seed`, `strength`, a new `output` directory and `core_directory` pointing at the installed training environment's `particle_sliders` package. The host reads the RAW's schema, then verifies the public geometry sources of that formulation before loading them (joint2: `joint2.py`, `anima_v2.py`, `reference.py`; cycle28: `anima_v2.py`, `reference.py`). Archived `H3-FP4-anima-v2-RAW` files from the 0.16.2 and 0.17.0 cycle28 workers keep replaying. The controller and artifact contain no provider code or pretrained weights.

Fresh Joint2 fits use Export v2 after the last requested update. The optimizer
worker requests native video and audio gradients through the same FP4 owner
connection and writes `adapter.pt.export-v2.json` beside the delivered RAW.
The receipt records the calibration decision and binds both the RAW and
`training.pt` by SHA-256. Keep the receipt with the delivered adapter. The
renderer checks it using the pinned, Torch-free `export_receipt.py` beside
the geometry in the training environment. The FULL and
the borrowed native bank retain the original weights for continuation.

## Evidence

Note: the evidence below is the archived cycle28 run, not the current joint2 recipe.

The CPU host used Torch 2.9.1 and the original PG 0.10.1 package. The isolated optimizer used Torch 2.13.0 CPU and PG 0.16.2 with the pinned modern core. A reduced random-weight native Diffusers MiniMaxH3Transformer3DModel with one refiner and one transformer block ran two CPU updates through the separate optimizer process. Both the video's and the audio's native outputs changed at unit strength. OFF reproduced the frozen model. FULL interruption and strict continuation reproduced every uninterrupted RAW tensor bit for bit. This fixture measures the paired training, gradient route and serialization. Fresh execution with the pretrained FP4 host, finished-media quality and the memory/time cost of this profile remain unmeasured.
