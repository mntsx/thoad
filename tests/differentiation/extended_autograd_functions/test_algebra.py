# Standard Library dependencies
import itertools
from typing import Callable

# PyTorch dependencies
import pytest
import torch
from torch import Tensor

# Internal dependencies
from tests.differentiation.utils import (
    check_derivatives,
    device,
    rand,
)

A: Tensor = rand(2, 3, seed=1)
S: Tensor = rand(3, 3, seed=4)
M: Tensor = rand(2, 3, 3, seed=6)


### LINEAR ALGEBRA


def _det(x: Tensor) -> Tensor:
    # Leibniz formula, that can be differentiated for singular matrices
    N: int = x.shape[-1]
    output: Tensor = torch.zeros_like(x[..., 0, 0])
    for permutation in itertools.permutations(range(N)):
        inversions: int = sum(p > q for p, q in itertools.combinations(permutation, 2))
        term: Tensor = torch.ones_like(output)
        for row, col in enumerate(permutation):
            term = term * x[..., row, col]
        output = output + (-1) ** inversions * term
    return output


@pytest.mark.parametrize("input", [S, M[:, :2, :2], A[:1, :1]])
def test_LinalgDetXBackward0(input: Tensor) -> None:
    check_derivatives(torch.linalg.det, input, reference=_det)
    check_derivatives(lambda x: torch.det(x) ** 2, input, order=2)


def test_LinalgDetXBackward0_singular() -> None:
    X: Tensor = M.clone()
    X[0, 1] = X[0, 0]  # rank 2
    Y: Tensor = torch.ones(size=(1, 3, 3), dtype=torch.float64, device=device)  # rank 1
    check_derivatives(torch.linalg.det, torch.cat((X, Y)), reference=_det)


@pytest.mark.parametrize(
    "function, input",
    [
        (torch.logdet, S @ S.T),
        (lambda x: torch.linalg.slogdet(x)[1], M),
        (lambda x: torch.logdet(x @ x.T), A[:, :2] + torch.eye(2, device=device)),
    ],
)
def test_LinalgSlogdetXBackward0(
    function: Callable[[Tensor], Tensor], input: Tensor
) -> None:
    check_derivatives(function, input)
