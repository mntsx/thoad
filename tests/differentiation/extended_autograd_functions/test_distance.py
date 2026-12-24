# Standard Library dependencies
from typing import Callable

# PyTorch dependencies
import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

# Internal dependencies
from thoad import backward
from tests.differentiation.utils import (
    check_cross_derivatives,
    check_derivatives,
    device,
    rand,
)

A: Tensor = rand(2, 3, seed=1)
B: Tensor = rand(2, 3, seed=2)
S: Tensor = rand(3, 3, seed=4)
V: Tensor = rand(3, seed=5)


### DISTANCES


def _pdist(x: Tensor, p: float) -> Tensor:
    # jacrev can not obtain the third derivative of torch.pdist
    rows: Tensor = torch.triu_indices(x.shape[0], x.shape[0], offset=1)
    difference: Tensor = x[rows[0]] - x[rows[1]]
    return torch.linalg.vector_norm(difference, ord=p, dim=1)


@pytest.mark.parametrize("p", [1.0, 2.0, 3.0, float("inf")])
def test_PdistXBackward0(p: float) -> None:
    check_derivatives(
        lambda x: F.pdist(x, p=p), S[:, :2], reference=lambda x: _pdist(x, p)
    )


def test_PdistXBackward0_repeated_rows() -> None:
    X: Tensor = torch.ones(size=(3, 2), device=device, requires_grad=True)
    backward(tensor=F.pdist(X), order=2)
    assert all(not bool(derivative.any()) for derivative in X.hgrad)


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: F.pairwise_distance(x, B), A),
        (lambda x: F.pairwise_distance(x, B, p=3, keepdim=True), A),
        (lambda x: F.pairwise_distance(x, B, p=1) ** 2, A),
    ],
)
def test_NormXBackward1(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)


def test_NormXBackward1_crossed() -> None:
    check_cross_derivatives(F.pairwise_distance, [A, V])


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: F.cosine_similarity(x, B), A),
        (lambda x: F.cosine_similarity(x, x**2, dim=0), A),
    ],
)
def test_cosine_similarity(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)


def test_cosine_similarity_crossed() -> None:
    check_cross_derivatives(F.cosine_similarity, [A, B])
