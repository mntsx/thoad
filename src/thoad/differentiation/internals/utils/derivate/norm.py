# Standard Library dependencies
import math
from typing import Union

# Pytorch dependencies
import torch
from torch import Tensor

# Internal dependencies
from thoad.differentiation.internals.utils.derivate.chain import reduced_chain_derivate
from thoad.differentiation.internals.utils.derivate.pow import power_derivates


def _embed_diagonal(tensor: Tensor, order: int) -> Tensor:
    """
    Place the rows of a tensor with shape (B, N) in the diagonal of a (B, N, ..., N) one.
    """
    B: int
    N: int
    B, N = tensor.shape
    embedded: Tensor = torch.zeros(
        size=(B, N**order), dtype=tensor.dtype, device=tensor.device
    )
    step: int = sum(N**k for k in range(order))
    embedded[:, ::step] = tensor
    return embedded.view(size=(B, *((N,) * order)))


def _absolute_power_derivate(tensor: Tensor, exponent: float, order: int) -> Tensor:
    """
    Returns the n-th derivative of |x|^p evaluated at x = `tensor` (0 where it is not
    defined).
    """
    coefficient: float = math.prod(exponent - k for k in range(order))
    if coefficient == 0:
        return torch.zeros_like(tensor)
    derivative: Tensor = coefficient * abs(tensor) ** (exponent - order)
    if order % 2 == 1:
        derivative = derivative * torch.sign(tensor)
    if exponent < order:
        derivative = torch.where(tensor == 0, torch.zeros_like(tensor), derivative)
    return derivative


def reduced_norm_derivate(
    tensor: Tensor, norm: Tensor, exponent: float, order: int
) -> Union[None, Tensor]:
    """
    N-th derivative of the p-norm of each row of `tensor`.

    Args:
        tensor (Tensor): input of the norm. Shape (B, N).
        norm (Tensor): norm of each row. Shape (B,).
        exponent (float): order p of the norm.
        order (int): order of the derivative.

    Returns:
        Tensor: derivative with shape (B, N, ..., N) (null where the norm is null).
    """
    assert order >= 1
    if math.isinf(exponent) or exponent == 0:
        # piecewise linear & piecewise constant norms
        if order > 1:
            return None
        if exponent == 0:
            return torch.zeros_like(tensor)
        selected: Tensor = abs(tensor) == norm.unsqueeze(dim=1)
        count: Tensor = selected.sum(dim=1, keepdim=True)
        return torch.sign(tensor) * selected / count
    outers: list[Tensor]
    outers = power_derivates(tensor=norm, exponent=(1 / exponent), order=order)
    inners: list[Union[None, Tensor]] = list()
    for k in range(1, order + 1):
        inner: Tensor
        inner = _absolute_power_derivate(tensor=tensor, exponent=exponent, order=k)
        inners.append(_embed_diagonal(tensor=inner, order=k))
    return reduced_chain_derivate(outers=outers, inners=inners, order=order)


def reduced_std_derivate(
    tensor: Tensor, std: Tensor, divisor: float, order: int
) -> Tensor:
    """
    N-th derivative of the standard deviation of each row of `tensor`.

    Args:
        tensor (Tensor): samples. Shape (B, N).
        std (Tensor): standard deviation of each row. Shape (B,).
        divisor (float): divisor of the variance (N - correction).
        order (int): order of the derivative.

    Returns:
        Tensor: derivative with shape (B, N, ..., N) (null where the deviation is null).
    """
    assert order >= 1
    B: int
    N: int
    B, N = tensor.shape
    constant: float = 2 / divisor if divisor > 0 else math.inf
    centering: Tensor = torch.eye(n=N, dtype=tensor.dtype, device=tensor.device) - 1 / N
    outers: list[Tensor] = power_derivates(tensor=std, exponent=0.5, order=order)
    # derivatives of the variance
    inners: list[Union[None, Tensor]] = [None for _ in range(order)]
    inners[0] = constant * (tensor - tensor.mean(dim=1, keepdim=True))
    if order >= 2:
        inners[1] = (constant * centering).expand(B, N, N)
    return reduced_chain_derivate(outers=outers, inners=inners, order=order)
