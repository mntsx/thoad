# Standard Library dependencies
import itertools
from typing import Any, Sequence, Tuple

# Pytorch dependencies
import torch
from torch import Tensor


def _inverse_product(inverse: Tensor, permutation: Sequence[int]) -> Tensor:
    """
    Given inverse matrices with shape (B, N, N), and the indices (r_k, c_k) of the
    element of the original matrix involved in each partiality, returns the product of
    the elements inverse[c_k, r_(permutation[k])]. Shape (B, N, N, ..., N, N).
    """
    order: int = len(permutation)
    einsum_args: list[Any] = list()
    for k, p in enumerate(permutation):
        einsum_args.extend([inverse, [0, 2 + 2 * k, 1 + 2 * p]])
    return torch.einsum(*einsum_args, list(range(1 + 2 * order)))


def _permutation_sign(permutation: Sequence[int]) -> int:
    inversions: int = sum(p > q for p, q in itertools.combinations(permutation, 2))
    return (-1) ** inversions


def _regular_det_derivate(tensor: Tensor, order: int) -> Tensor:
    """
    Generalized Jacobi formula, for matrices that can be inverted: product of the
    determinant and the minors of order n of the inverse matrix.
    """
    B: int
    N: int
    B, N, _ = tensor.shape
    inverse: Tensor = torch.linalg.inv(tensor)
    derivative: Tensor = torch.zeros(
        size=(B, *((N,) * (2 * order))), dtype=tensor.dtype, device=tensor.device
    )
    for permutation in itertools.permutations(range(order)):
        term: Tensor = _inverse_product(inverse=inverse, permutation=permutation)
        derivative = derivative + _permutation_sign(permutation=permutation) * term
    view: Tuple[int, ...] = (B, *((1,) * (2 * order)))
    return torch.linalg.det(tensor).view(size=view) * derivative


def _singular_det_derivate(tensor: Tensor, order: int) -> Tensor:
    """
    The determinant is linear over each row, so each derivative is the determinant of the
    matrix whose involved rows have been replaced by unit vectors (0 if any is repeated).
    """
    B: int
    N: int
    B, N, _ = tensor.shape
    device: torch.device = tensor.device
    sizes: Tuple[int, ...] = (N,) * (2 * order)
    # each column contains the indices (r_1, c_1, r_2, c_2, ...) of a partial derivative
    indices: Tensor = torch.cartesian_prod(
        *(torch.arange(end=sz, device=device) for sz in sizes)
    ).T
    rows: Tensor = indices[0::2]
    cols: Tensor = indices[1::2]
    count: int = indices.shape[1]
    positions: Tensor = torch.arange(end=count, device=device)
    unit_vectors: Tensor = torch.eye(n=N, dtype=tensor.dtype, device=device)
    matrices: Tensor = tensor.unsqueeze(dim=1).repeat(1, count, 1, 1)
    valid: Tensor = torch.ones(size=(count,), dtype=torch.bool, device=device)
    for k in range(order):
        matrices[:, positions, rows[k]] = unit_vectors[cols[k]]
        for l in range(k):
            valid &= rows[k] != rows[l]
    return (torch.linalg.det(matrices) * valid).view(size=(B, *sizes))


def det_derivate(tensor: Tensor, order: int) -> Tensor:
    """
    N-th derivative of the determinant of a batch of matrices with shape (B, N, N).
    Returns a tensor of shape (B, N, N, ..., N, N).
    """
    assert order >= 1
    N: int = tensor.shape[-1]
    singular: Tensor = torch.linalg.matrix_rank(tensor) < N
    derivative: Tensor = torch.zeros(
        size=(tensor.shape[0], *((N,) * (2 * order))),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    if not bool(singular.all()):
        regular: Tensor = _regular_det_derivate(tensor=tensor[~singular], order=order)
        derivative[~singular] = regular
    if bool(singular.any()):
        derivative[singular] = _singular_det_derivate(
            tensor=tensor[singular], order=order
        )
    return derivative


def logabsdet_derivate(tensor: Tensor, order: int) -> Tensor:
    """
    N-th derivative of log(|det(X)|) for a batch of matrices with shape (B, N, N).
    Returns a tensor of shape (B, N, N, ..., N, N).

    Each derivative of the inverse matrix is d(X^-1) = -X^-1 * dX * X^-1, what results in
    a sum over the (n-1)! cyclic orderings of the partialities:
      (-1)^(n-1) * sum(trace(X^-1 * dX_1 * X^-1 * dX_(c_2) * ... * X^-1 * dX_(c_n)))
    """
    assert order >= 1
    inverse: Tensor = torch.linalg.inv(tensor)
    N: int = tensor.shape[-1]
    derivative: Tensor = torch.zeros(
        size=(tensor.shape[0], *((N,) * (2 * order))),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    for ordering in itertools.permutations(range(1, order)):
        cycle: Tuple[int, ...] = (0, *ordering)
        permutation: list[int] = [0 for _ in range(order)]
        for k, p in enumerate(cycle):
            permutation[p] = cycle[(k + 1) % order]
        derivative = derivative + _inverse_product(
            inverse=inverse, permutation=permutation
        )
    return (-1) ** (order - 1) * derivative
