# Standard Library dependencies
from typing import Callable

# PyTorch dependencies
import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

# Internal dependencies
from tests.differentiation.utils import (
    check_derivatives,
    device,
    rand,
)

C: Tensor = rand(2, 3, low=-1.7, high=1.7, seed=3)


### HARD FUNCTIONS


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: F.hardtanh(x) ** 3, C),
        (lambda x: F.hardtanh(x, -0.5, 0.2) ** 3, C),
        (
            lambda x: F.hardtanh(x) ** 3,
            torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], device=device).double(),
        ),
    ],
)
def test_HardtanhXBackward0(
    function: Callable[[Tensor], Tensor], input: Tensor
) -> None:
    check_derivatives(function, input)


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: F.hardshrink(x) ** 3, C),
        (lambda x: F.hardshrink(x, lambd=1.0) ** 3, C),
        (
            lambda x: F.hardshrink(x) ** 3,
            torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], device=device).double(),
        ),
    ],
)
def test_HardshrinkXBackward0(
    function: Callable[[Tensor], Tensor], input: Tensor
) -> None:
    check_derivatives(function, input)


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: F.softshrink(x) ** 3, C),
        (lambda x: F.softshrink(x, lambd=0.2) ** 3, C),
        (
            lambda x: F.softshrink(x) ** 3,
            torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], device=device).double(),
        ),
    ],
)
def test_SoftshrinkXBackward0(
    function: Callable[[Tensor], Tensor], input: Tensor
) -> None:
    check_derivatives(function, input)


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: F.threshold(x, 0.1, 0.5) ** 3, C),
        (
            lambda x: F.threshold(x, 0.0, 0.5) ** 3,
            torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], device=device).double(),
        ),
    ],
)
def test_ThresholdXBackward0(
    function: Callable[[Tensor], Tensor], input: Tensor
) -> None:
    check_derivatives(function, input)


def test_tanhshrink() -> None:
    check_derivatives(F.tanhshrink, C)
