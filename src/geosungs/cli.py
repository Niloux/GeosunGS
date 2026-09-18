"""CLI imports CUDA-dependent modules only for commands that need them."""

import argparse
import json

from .config import load_config


def main():
    parser = argparse.ArgumentParser(prog="geosungs")
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "inspect"):
        p = sub.add_parser(command)
        p.add_argument("--config", required=True)
        p.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
        if command == "train":
            p.add_argument(
                "--profile-steps",
                type=int,
                default=0,
                help="Record N normal training steps; 0 disables profiling",
            )
            p.add_argument(
                "--profile-start",
                type=int,
                default=1100,
                help="Absolute zero-based update index to start profiling",
            )
            p.add_argument("--resume", help="Trusted checkpoint; choose a NEW output directory")
            p.add_argument(
                "--stop-after", type=int, help="Stop at this absolute step; preserve LR schedule"
            )
    p = sub.add_parser("export")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--component", choices=("foreground", "sky", "combined"), default="foreground")
    p.add_argument(
        "--bounds",
        nargs=6,
        type=float,
        metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"),
        help="Optional world-space box; selects Gaussian centers",
    )
    p = sub.add_parser("evaluate")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True, help="New evaluation output directory")
    p.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    sub.add_parser("doctor")
    args = parser.parse_args()
    try:
        if args.command == "doctor":
            import shutil

            import torch

            from . import GSPLAT_REVISION

            print(
                json.dumps(
                    {
                        "gsplat_revision": GSPLAT_REVISION,
                        "torch": torch.__version__,
                        "cuda_runtime": torch.version.cuda,
                        "cuda_available": torch.cuda.is_available(),
                        "nvcc": shutil.which("nvcc"),
                    },
                    indent=2,
                )
            )
        elif args.command == "evaluate":
            from .evaluation import evaluate_checkpoint

            evaluate_checkpoint(args.checkpoint, args.output, args.set)
        elif args.command == "export":
            from .trainer import export_checkpoint

            export_checkpoint(args.checkpoint, args.output, args.component, args.bounds)
        else:
            cfg = load_config(args.config, args.set)
            if args.command == "inspect":
                from .data import Scene
                from .trainer import validate_scene

                scene = Scene(cfg.data)
                validate_scene(scene, cfg)
                print(json.dumps(scene.manifest(), indent=2))
            else:
                from .trainer import train

                train(
                    cfg,
                    resume=args.resume,
                    stop_after=args.stop_after,
                    profile_start=args.profile_start,
                    profile_steps=args.profile_steps,
                )
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as e:
        parser.exit(2, f"geosungs: {e}\n")
