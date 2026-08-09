"""Verify that the local environment can construct YOLO26 detect/segment models."""

from __future__ import annotations

import cv2
import torch

from maple_auto.runtime_environment import configure_vision_runtime_directories

configure_vision_runtime_directories()

import ultralytics
from ultralytics import YOLO


def verify_yolo26_environment() -> dict[str, object]:
    """Construct packaged YOLO26 nano architectures and report GPU availability.

    No weights or datasets are downloaded. A missing YOLO26 YAML raises the
    original Ultralytics error, which indicates that the installed package is too
    old for this project.
    """

    detection_model = YOLO("yolo26n.yaml", task="detect")
    segmentation_model = YOLO("yolo26n-seg.yaml", task="segment")
    cuda_available = torch.cuda.is_available()
    return {
        "ultralytics_version": ultralytics.__version__,
        "torch_version": torch.__version__,
        "opencv_version": cv2.__version__,
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_available else None,
        "detection_model_class": type(detection_model.model).__name__,
        "segmentation_model_class": type(segmentation_model.model).__name__,
    }


def main() -> None:
    """Print a compact environment report after both YOLO26 architectures load."""

    report = verify_yolo26_environment()
    for report_name, report_value in report.items():
        print(f"{report_name}={report_value}")


if __name__ == "__main__":
    main()
