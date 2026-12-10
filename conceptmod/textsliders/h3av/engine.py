"""The released ParticleGAN owner for H3 video and stereo-audio training.

Fresh fits use the shared-net joint2 stamp (particle-joint2-r16-v1). Archived
anima-2b-v2 cycle28 FULLs still resume through their own profile and game.
"""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from socket import socket

import torch
from particle_sliders import anima_v2, joint2
from particle_sliders.anima_v2_game import AnimaV2Game
from particle_sliders.joint2_game import Joint2Game
from particle_sliders.lifecycle import atomic_save
from torch.nn.functional import pad

from .bank import CYCLE28, JOINT2, Bank
from .wire import Channel


class _AVField:
    """Keep true native positions and one shared psi for both candidate/reference and AV."""

    def __init__(self, layout):
        video_rows, self.video_channels, audio_rows, self.audio_channels = layout
        self.video_rows, self.audio_rows = video_rows, audio_rows
        super().__init__(max(self.video_channels, self.audio_channels), channel_axis=-1)

    def field(self, vector):
        split = self.video_rows * self.video_channels
        video, audio = vector.split(
            (split, self.audio_rows * self.audio_channels), dim=1
        )
        video = video.reshape(-1, self.video_rows, self.video_channels)
        audio = audio.reshape(-1, self.audio_rows, self.audio_channels)
        # H3 uses 96 features per video patch and 32 per audio row. Constant
        # padding is confined to psi. PG draws noise only for actual coordinates.
        return torch.cat(
            (
                pad(video, (0, self.channels - self.video_channels)),
                pad(audio, (0, self.channels - self.audio_channels)),
            ),
            dim=1,
        )

    def forward(self, response, condition):
        reference, neutral = (self.field(part) for part in condition.chunk(2, dim=1))
        packed = torch.cat((reference.flatten(1), neutral.flatten(1)), dim=1)
        return super().forward(self.field(response), packed)


class AVCritic(_AVField, anima_v2.PairedFormCritic):
    """Archived cycle28 paired-form critic over the native AV positions."""


class AVJoint2Critic(_AVField, joint2.JointComparatorCritic):
    """Plain joint2 comparator over the native AV positions (H3 carries no memory channel)."""


# formulation -> (profile module, critic, game, packet schema stem)
PROFILES = {
    JOINT2: (joint2, AVJoint2Critic, Joint2Game, "H3-FP4-joint2"),
    CYCLE28: (anima_v2, AVCritic, AnimaV2Game, "H3-FP4-anima-v2"),
}


@dataclass
class Row:
    index: int
    target: torch.Tensor
    neutral: torch.Tensor


class RemoteResponse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, backend, index, *parameters):
        backend.sync()
        ctx.backend, ctx.index = backend, index
        return backend.wire.call("forward", index=index)["response"]

    @staticmethod
    def backward(ctx, cotangent):
        gradients = ctx.backend.wire.call(
            "vjp", index=ctx.index, cotangent=cotangent.detach().cpu()
        )["gradients"]
        return None, None, *gradients


class Backend:
    def __init__(self, wire, bank, identity):
        self.wire, self.network, self.identity = wire, bank, identity
        self.versions = None

    def metadata(self):
        return self.identity

    def sync(self):
        versions = tuple(p._version for p in self.network.parameters())
        if versions != self.versions:
            self.wire.call("load", state=self.network.state_dict())
            self.versions = versions

    def generated(self, row):
        return RemoteResponse.apply(self, row.index, *self.network.parameters())


def train(channel):
    channel.send({"core": str(Path(joint2.__file__).resolve().parent)})
    job = channel.receive()
    config, identity = job["config"], job["identity"]
    if job.get("profile") not in PROFILES:
        raise ValueError("H3 job must name the joint2 or archived cycle28 formulation")
    winner, Critic, Game, schema = PROFILES[job["profile"]]
    if "product_sources" in identity:
        from .native import _product_sources

        if _product_sources() != identity["product_sources"]:
            raise ValueError(
                "H3 FP4 host and engine require the same product source revision"
            )
    out = Path(job["output"])
    out.mkdir(parents=True, exist_ok=True)
    full, raw = out / "training.pt", out / "adapter.pt"
    from filelock import FileLock

    with FileLock(out / ".training.lock", timeout=0):
        resume = job.get("resume")
        if (full.exists() or raw.exists()) and (
            not resume or not full.exists() or not full.samefile(resume)
        ):
            raise FileExistsError(
                "Use a new H3 output directory or resume its matching FULL"
            )
        packet = (
            torch.load(resume, map_location="cpu", weights_only=True)
            if resume
            else None
        )
        torch.manual_seed(config["seed"])
        bank = Bank(winner, identity["sites"])
        critic = Critic(identity["layout"])
        backend = Backend(channel, bank, identity)
        contract = {"profile": winner.geometry(), "training": config, "host": identity}
        if packet:
            if (
                packet.get("schema") != schema + "-FULL"
                or packet.get("contract") != contract
            ):
                raise ValueError("H3 FULL model, recipe, layout or source differs")
            init = packet["initialization"]
        else:
            init = winner.initialize_fresh(
                bank,
                critic,
                seed=config["seed"],
                cohort_id=winner.PROFILE,
                source_identity=identity,
                particles=bank.particles,
            )
        rows = [Row(i, pair[0], pair[1]) for i, pair in enumerate(job["pairs"])]
        condition = winner.pair_condition(
            torch.cat([r.target for r in rows]), torch.cat([r.neutral for r in rows])
        )
        game = Game(
            backend,
            rows,
            critic,
            conditions=condition,
            particles=bank.particles,
            response_domain="continuous_vector",
            batch_size=config["batch"],
            seed=config["seed"],
            total_steps=config["steps"],
            recipe_overrides=config["recipe_overrides"],
        )
        if packet:
            game.load_state_dict(packet["game"])
        stop = job.get("stop_after") or config["steps"]
        if not game.completed_steps <= stop <= config["steps"]:
            raise ValueError("H3 stop_after must be within the remaining fixed budget")
        if not full.exists() and packet and game.completed_steps == stop:
            atomic_save(full, packet)
        while game.completed_steps < stop:
            backend.versions = None
            metrics = game.step()
            atomic_save(
                full,
                {
                    "schema": schema + "-FULL",
                    "contract": contract,
                    "initialization": init,
                    "game": game.state_dict(),
                    "last": metrics,
                },
            )
        atomic_save(
            raw,
            {
                "schema": schema + "-RAW",
                "host": identity,
                "profile": winner.geometry(),
                "completed_steps": game.completed_steps,
                "state": bank.state_dict(),
            },
        )
        channel.send({"operation": "done", "completed_steps": game.completed_steps})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--fd", type=int, required=True)
    args = parser.parse_args()
    with socket(fileno=args.fd) as local:
        channel = Channel(local)
        try:
            train(channel)
        except BaseException as error:
            channel.send({"error": f"{type(error).__name__}: {error}"})
            raise
        finally:
            channel.close()


if __name__ == "__main__":
    main()
