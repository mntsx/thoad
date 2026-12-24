# Pytorch dependencies
import torch
from torch import Tensor

# Internal dependencies
from thoad.differentiation.internals.utils.combinatorics import set_partitions
from thoad.differentiation.internals.utils.derivate.pow import power_derivates


def hypot_derivate(
    input: Tensor, other: Tensor, output: Tensor, order_0: int, order_1: int
) -> Tensor:
    """
    Returns the derivative of hypot(x, y) = (x^2 + y^2)^(1/2), differentiating `order_0`
    times with respect to x = `input` and `order_1` times with respect to y = `other`.
    """
    order: int = order_0 + order_1
    assert order >= 1
    outers: list[Tensor] = power_derivates(tensor=output, exponent=0.5, order=order)
    variables: list[int] = [*(order_0 * [0]), *(order_1 * [1])]
    derivative: Tensor = torch.zeros_like(output)
    for blocks in set_partitions(size=order):
        term: Tensor = outers[len(blocks) - 1]
        for block in blocks:
            # x^2 + y^2 has no crossed derivatives nor derivatives of order 3
            involved: set[int] = set(variables[d] for d in block)
            if len(block) == 1:
                term = term * 2 * (input if variables[block[0]] == 0 else other)
            elif len(block) == 2 and len(involved) == 1:
                term = term * 2
            else:
                term = term * 0
        derivative = derivative + term
    return derivative
