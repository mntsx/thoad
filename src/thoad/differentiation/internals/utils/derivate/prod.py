# Standard Library dependencies
import math
from typing import Tuple

# Pytorch dependencies
import torch
from torch import Tensor


def distinct_mask(size: int, order: int, device: torch.device) -> Tensor:
    """
    Boolean mask with shape (size,) * order that marks the entries whose indices are all
    distinct.
    """
    idx: Tensor = torch.arange(size, device=device)
    grids: Tuple[Tensor, ...] = torch.meshgrid(*([idx] * order), indexing="ij")
    mask: Tensor = torch.ones(grids[0].shape, dtype=torch.bool, device=device)
    for i in range(order):
        for j in range(i + 1, order):
            mask &= grids[i] != grids[j]
    return mask


def excluded_products(product: Tensor, zeros: Tensor, x: Tensor, order: int) -> Tensor:
    """
    Products that remain after removing `order` factors, computed without dividing by
    zero: null factors are tracked apart and the product is null if any of them remains.

    Args:
        product (Tensor): product of the non-null factors. Shape (*, 1, ..., 1).
        zeros (Tensor): number of null factors. Shape (*, 1, ..., 1).
        x (Tensor): factors. Shape (B, N).
        order (int): number of factors to remove.
    """
    B: int
    N: int
    B, N = x.shape
    null: Tensor = x == 0
    inv: Tensor = torch.where(null, torch.ones_like(x), x).reciprocal()
    result: Tensor = product
    remaining: Tensor = zeros
    offset: int = product.ndim - order - 1
    for k in range(order):
        view: Tuple[int, ...]
        view = (B, *((1,) * offset), *((1,) * k), N, *((1,) * (order - k - 1)))
        result = result * inv.view(size=view)
        remaining = remaining - null.view(size=view).to(dtype=zeros.dtype)
    result = torch.where(remaining == 0, result, torch.zeros_like(result))
    return result * distinct_mask(size=N, order=order, device=x.device)


def prod0_derivate(tensor: Tensor, order: int) -> Tensor:
    """
    N-th derivative of prod(x):
      shape (1, d**order), entry = product of the x[j] with j not in {i1, ..., iN} if all
      i's are distinct (0 otherwise).
    """
    x: Tensor = tensor.reshape(1, -1)
    derivative: Tensor
    derivative = prod1_derivate(input=x, dim=1, order=order)
    return derivative


def prod1_derivate(input: Tensor, dim: int, order: int) -> Tensor:
    """
    Vectorized n-th cross-derivative of prod(input, dim).
    Returns a tensor of shape (...batch_dims, N, ..., N).
    """
    x: Tensor = input.movedim(dim, -1)
    batch_shape: Tuple[int, ...] = tuple(x.shape[:-1])
    N: int = x.shape[-1]
    B: int = math.prod(batch_shape)
    x = x.reshape(B, N)
    null: Tensor = x == 0
    view: Tuple[int, ...] = (B, *((1,) * order))
    product: Tensor = torch.where(null, torch.ones_like(x), x).prod(dim=1)
    derivative: Tensor = excluded_products(
        product=product.view(size=view),
        zeros=null.sum(dim=1).view(size=view),
        x=x,
        order=order,
    )
    return derivative.reshape(*batch_shape, *((N,) * order))


def cumprod_derivate(input: Tensor, dim: int, order: int) -> Tensor:
    """
    Vectorized n-th cross-derivative of cumprod(input, dim).
    Returns a tensor of shape (...batch_dims, N, N, ..., N), where the first N
    corresponds to the output.
    """
    x: Tensor = input.movedim(dim, -1)
    N: int = x.shape[-1]
    # express each output as the product of a row
    involved: Tensor = torch.ones(size=(N, N), dtype=torch.bool, device=x.device).tril()
    rows: Tensor = torch.where(
        involved, x.unsqueeze(dim=-2), torch.ones_like(x[..., :1, None])
    )
    derivative: Tensor = prod1_derivate(input=rows, dim=-1, order=order)
    # discard inputs placed after the output
    for k in range(order):
        view: Tuple[int, ...] = (N, *((1,) * k), N, *((1,) * (order - k - 1)))
        derivative = derivative * involved.view(size=view)
    return derivative
