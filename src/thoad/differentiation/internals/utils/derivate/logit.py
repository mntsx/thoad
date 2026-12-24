# Standard Library dependencies
import math

# Pytorch dependencies
from torch import Tensor


def logit_derivate(tensor: Tensor, order: int) -> Tensor:
    """
    Returns the n-th derivative of logit(x) = log(x) - log(1 - x) (n >= 1).

    Formula:
      d^n/dx^n [logit(x)] = (n-1)! * ((-1)^(n-1) / x^n + 1 / (1 - x)^n)
    """
    assert order >= 1
    sign: int = (-1) ** (order - 1)
    factorial_term: int = math.factorial(order - 1)
    return factorial_term * (sign / tensor**order + 1 / (1 - tensor) ** order)
