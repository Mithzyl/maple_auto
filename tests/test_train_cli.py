"""Tests for explicit accelerator selection in the training command."""

import pytest
import torch

from maple_auto.cli.train import build_argument_parser, validate_training_device


def test_mps_request_fails_instead_of_silently_using_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unavailable MPS backend must not produce a mislabeled CPU benchmark."""

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="MPS.*unavailable"):
        validate_training_device("mps")


def test_cpu_request_remains_valid_when_mps_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CPU training must remain available independently of the MPS backend."""

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    validate_training_device("cpu")


def test_training_parser_accepts_bounded_early_stopping_patience() -> None:
    """Training plans must be able to stop after validation stops improving."""

    args = build_argument_parser().parse_args(
        ["--data", "dataset.yaml", "--patience", "8"]
    )

    assert args.patience == 8
