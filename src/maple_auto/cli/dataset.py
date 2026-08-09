"""Generate a YOLO26 detection or segmentation dataset from sprite assets."""

from __future__ import annotations

import argparse
from pathlib import Path

from maple_auto.dataset import DatasetBuildConfig, SyntheticEntityDatasetBuilder


def build_argument_parser() -> argparse.ArgumentParser:
    """Create the dataset builder command-line parser."""

    parser = argparse.ArgumentParser(description="Build a synthetic MapleStory entity dataset.")
    parser.add_argument("--asset-root", type=Path, default=Path("data/assets"))
    parser.add_argument("--output-root", type=Path, default=Path("data/generated/entities"))
    parser.add_argument("--background-dir", type=Path)
    parser.add_argument("--task", choices=("detect", "segment"), default="segment")
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--train-images", type=int, default=400)
    parser.add_argument("--validation-images", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260809)
    return parser


def build_requested_dataset(args: argparse.Namespace) -> Path:
    """Build the requested dataset and return its generated YAML path."""

    config = DatasetBuildConfig(
        image_size=args.image_size,
        train_image_count=args.train_images,
        validation_image_count=args.validation_images,
        task=args.task,
        random_seed=args.seed,
    )
    builder = SyntheticEntityDatasetBuilder(
        asset_root=args.asset_root,
        output_root=args.output_root,
        config=config,
        background_directory=args.background_dir,
    )
    return builder.build()


def main() -> None:
    """Run dataset construction and print the exact YOLO configuration path."""

    parser = build_argument_parser()
    yaml_path = build_requested_dataset(parser.parse_args())
    print(f"dataset_yaml={yaml_path.resolve()}")


if __name__ == "__main__":
    main()
