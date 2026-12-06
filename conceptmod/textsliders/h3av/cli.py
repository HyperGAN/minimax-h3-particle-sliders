"""Fit an H3 FP4 slider or render matched audiovisual outputs inside its existing native owner."""

import argparse
import json
from importlib import import_module
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("train", "render-pair"))
    parser.add_argument("job", type=Path)
    parser.add_argument(
        "--runner-factory",
        required=True,
        metavar="MODULE:FUNCTION",
        help="launcher's context factory returning an admitted original FP4 Runner",
    )
    args = parser.parse_args(argv)
    module, member = args.runner_factory.split(":", 1)
    factory = getattr(import_module(module), member)
    job = json.loads(args.job.read_text())
    with factory() as runner:
        from .native import fit, render_pair

        function = fit if args.operation == "train" else render_pair
        print(json.dumps(function(runner, **job), allow_nan=False))


if __name__ == "__main__":
    main()
