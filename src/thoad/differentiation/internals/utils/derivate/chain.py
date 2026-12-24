# Standard Library dependencies
from typing import Any, Sequence, Tuple, Union

# Pytorch dependencies
import torch
from torch import Tensor

# Internal dependencies
from thoad.differentiation.internals.utils.combinatorics import set_partitions


def elementwise_chain_derivate(
    outers: Sequence[Tensor],
    inners: Sequence[Tensor],
    order: int,
) -> Tensor:
    """
    Compute the `order`-th derivative of f(g(x)) elementwise (Faà di Bruno).

    Args:
        outers (Sequence[Tensor]): f^(k)(g(x)) for k = 1, ..., order.
        inners (Sequence[Tensor]): g^(k)(x) for k = 1, ..., order.
    """
    assert order >= 1
    derivative: Tensor = torch.zeros_like(outers[0])
    for blocks in set_partitions(size=order):
        term: Tensor = outers[len(blocks) - 1]
        for block in blocks:
            term = term * inners[len(block) - 1]
        derivative = derivative + term
    return derivative


def reduced_chain_derivate(
    outers: Sequence[Tensor],
    inners: Sequence[Union[None, Tensor]],
    order: int,
) -> Tensor:
    """
    Compute the `order`-th derivative of f(g(x)), where g maps each row of x to a scalar.

    Args:
        outers (Sequence[Tensor]): f^(k)(g(x)) for k = 1, ..., order. Shape (B,).
        inners (Sequence[Union[None, Tensor]]): k-th derivatives of g(x) for
            k = 1, ..., order (None if they are null). Shape (B, N, ..., N).

    Returns:
        Tensor: derivative with shape (B, N, ..., N).
    """
    assert order >= 1
    derivative: Union[None, Tensor] = None
    for blocks in set_partitions(size=order):
        einsum_args: list[Any] = [outers[len(blocks) - 1], [0]]
        null: bool = False
        for block in blocks:
            inner: Union[None, Tensor] = inners[len(block) - 1]
            null |= inner is None
            einsum_args.extend([inner, [0, *(1 + d for d in block)]])
        if not null:
            output_indices: Tuple[int, ...] = tuple(range(1 + order))
            term: Tensor = torch.einsum(*einsum_args, output_indices)
            derivative = term if derivative is None else derivative + term
    assert derivative is not None
    return derivative
