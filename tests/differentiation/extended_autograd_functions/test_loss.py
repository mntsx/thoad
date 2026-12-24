# Standard Library dependencies
from typing import Union

# PyTorch dependencies
import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

# Internal dependencies
from tests.differentiation.utils import (
    check_cross_derivatives,
    check_derivatives,
    device,
    rand,
)

B: Tensor = rand(2, 3, seed=2)
C: Tensor = rand(2, 3, low=-1.7, high=1.7, seed=3)
V: Tensor = rand(3, seed=5)
T: Tensor = torch.tensor([2, 0], device=device)
W: Tensor = torch.tensor([0.2, 1.0, 0.7], device=device).double()


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("weight", [None, W])
@pytest.mark.parametrize("ignore_index", [-100, 0, 2])
def test_NllLossXBackward0(
    reduction: str, weight: Union[None, Tensor], ignore_index: int
) -> None:
    def function(x: Tensor) -> Tensor:
        return F.cross_entropy(
            x, T, weight=weight, ignore_index=ignore_index, reduction=reduction
        )

    check_derivatives(function, C)
    check_derivatives(lambda x: function(x**2) ** 2, C, order=2)


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("weight", [None, W[:2]])
def test_NllLoss2DXBackward0(reduction: str, weight: Union[None, Tensor]) -> None:
    target: Tensor = torch.tensor([[[0, 1, 1], [1, -100, 0]]], device=device)
    X: Tensor = rand(1, 2, 2, 3, seed=7)
    check_derivatives(
        lambda x: F.cross_entropy(x, target, weight=weight, reduction=reduction),
        X,
        order=2,
    )


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_cross_entropy_smoothing(reduction: str) -> None:
    target: Tensor = torch.tensor([2, -100], device=device)
    check_derivatives(
        lambda x: F.cross_entropy(x, target, label_smoothing=0.1, reduction=reduction),
        C,
    )


def test_cross_entropy_probabilities() -> None:
    probabilities: Tensor = F.softmax(B, dim=1)
    check_derivatives(lambda x: F.cross_entropy(x, probabilities), C)
    check_cross_derivatives(F.cross_entropy, [C, probabilities])


def test_cross_entropy_unbatched() -> None:
    check_derivatives(lambda x: F.cross_entropy(x, T[0]), V)


@pytest.mark.parametrize("log_target", [True, False])
def test_kl_div(log_target: bool) -> None:
    check_derivatives(lambda x: F.kl_div(x, B, log_target=log_target), C)


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_HuberLossXBackward0(reduction: str) -> None:
    def function(x: Tensor, y: Tensor) -> Tensor:
        return F.huber_loss(x, y, reduction=reduction, delta=0.7)

    check_derivatives(lambda x: function(x, B), C)
    check_derivatives(lambda x: function(B, x) ** 2, C)
    check_cross_derivatives(function, [C, B])


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_SmoothL1LossXBackward0(reduction: str) -> None:
    def function(x: Tensor, y: Tensor) -> Tensor:
        return F.smooth_l1_loss(x, y, reduction=reduction, beta=0.7)

    check_derivatives(lambda x: function(x, B), C)
    check_derivatives(lambda x: function(B, x) ** 2, C)
    check_cross_derivatives(function, [C, B])


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_l1_loss(reduction: str) -> None:
    def function(x: Tensor, y: Tensor) -> Tensor:
        return F.l1_loss(x, y, reduction=reduction)

    check_derivatives(lambda x: function(x, B), C)
    check_derivatives(lambda x: function(B, x) ** 2, C)
    check_cross_derivatives(function, [C, B])
