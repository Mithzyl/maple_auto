"""Train a YOLO26 detector or segmenter on a generated MapleStory dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from maple_auto.runtime_environment import configure_vision_runtime_directories

configure_vision_runtime_directories()

from ultralytics import YOLO


def build_argument_parser() -> argparse.ArgumentParser:
    """Create bounded training arguments with YOLO26 nano defaults."""

    parser = argparse.ArgumentParser(description="Train YOLO26 on MapleStory entities.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--task", choices=("detect", "segment"), default="segment")
    parser.add_argument(
        "--model",
        default=None,
        help="Ultralytics model path; defaults to yolo26n.pt or yolo26n-seg.pt.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument(
        "--patience",
        type=int,
        default=20,
        help="Stop after this many epochs without validation improvement; 0 disables it.",
    )
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--project", type=Path, default=Path("runs/entities"))
    parser.add_argument("--name", default="yolo26n_segment")
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable automatic mixed precision; use --no-amp for fully offline smoke tests.",
    )
    parser.add_argument(
        "--architecture-only",
        action="store_true",
        help="Construct the packaged YOLO26 YAML without downloading weights or training.",
    )
    return parser


def validate_training_device(device: str) -> None:
    """Reject an unavailable MPS request before Ultralytics can fall back to CPU.

    CPU and CUDA selection keep their existing Ultralytics behavior.  MPS is
    checked here because current Ultralytics versions may accept ``mps`` and
    then train on CPU, which makes device benchmarks and run names misleading.
    """

    if device.strip().lower().startswith("mps") and not torch.backends.mps.is_available():
        raise RuntimeError(
            "MPS was requested but is unavailable to this PyTorch process; "
            "use --device cpu or fix the local PyTorch/macOS compatibility first"
        )


def train_requested_model(args: argparse.Namespace) -> object:
    """Validate arguments, construct YOLO26, and optionally start local training."""

    if not args.data.is_file():
        raise FileNotFoundError(f"Dataset YAML does not exist: {args.data}")
    if args.epochs < 1 or args.epochs > 10_000:
        raise ValueError("--epochs must be between 1 and 10000")
    if args.patience < 0 or args.patience > 1_000:
        raise ValueError("--patience must be between 0 and 1000")
    if args.image_size < 128 or args.image_size > 2048:
        raise ValueError("--image-size must be between 128 and 2048")
    if args.batch == 0 or args.batch < -1:
        raise ValueError("--batch must be -1 or a positive integer")
    if args.workers < 0 or args.workers > 64:
        raise ValueError("--workers must be between 0 and 64")
    validate_training_device(args.device)

    model_stem = "yolo26n-seg" if args.task == "segment" else "yolo26n"
    model_source = args.model or f"{model_stem}.pt"
    if args.architecture_only and args.model is None:
        model_source = f"{model_stem}.yaml"
    model = YOLO(model_source, task=args.task)
    if args.architecture_only:
        return model
    uses_pretrained_weights = Path(str(model_source)).suffix.lower() == ".pt"
    return model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.image_size,
        batch=args.batch,
        workers=args.workers,
        project=str(args.project.resolve()),
        name=args.name,
        device=args.device,
        amp=args.amp,
        pretrained=uses_pretrained_weights,
        exist_ok=False,
    )


def main() -> None:
    """Run local YOLO26 construction or training and print the selected device."""

    parser = build_argument_parser()
    args = parser.parse_args()
    print(
        f"torch={torch.__version__} cuda_available={torch.cuda.is_available()} "
        f"device={args.device}"
    )
    train_requested_model(args)


if __name__ == "__main__":
    main()
