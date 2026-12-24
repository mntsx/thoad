# Standard Library dependencies
from typing import Union

# Pytorch dependencies
import torch
from torch import Tensor


def _quadratic_power_derivate(
    tensor: Tensor,
    constant: float,
    quadratic: float,
    exponent: float,
    order: int,
) -> Tensor:
    """
    Returns the n-th derivative of y(x) = u(x)^p, with u(x) = constant + quadratic * x^2.

    Differentiating n times the identity u * y' = p * u' * y results in the recurrence:
      u * y^(n+1) = (p - n) * u' * y^(n) + n * (p - (n - 1) / 2) * u'' * y^(n-1)
    """
    u0: Tensor = constant + quadratic * tensor**2
    u1: Tensor = 2 * quadratic * tensor
    u2: float = 2 * quadratic
    previous: Tensor = torch.zeros_like(tensor)
    current: Tensor = u0**exponent
    for n in range(order):
        following: Tensor = (exponent - n) * u1 * current
        following = following + n * (exponent - (n - 1) / 2) * u2 * previous
        previous, current = (current, following / u0)
    return current


def asin_derivate(tensor: Tensor, order: int) -> Tensor:
    """
    Returns the n-th derivative of asin(x) (n >= 1), where asin'(x) = (1 - x^2)^(-1/2).
    """
    assert order >= 1
    return _quadratic_power_derivate(
        tensor=tensor, constant=1, quadratic=-1, exponent=-0.5, order=(order - 1)
    )


def acos_derivate(tensor: Tensor, order: int) -> Tensor:
    """
    Returns the n-th derivative of acos(x) (n >= 1), where acos'(x) = -asin'(x).
    """
    return -asin_derivate(tensor=tensor, order=order)


def atan_derivate(tensor: Tensor, order: int) -> Tensor:
    """
    Returns the n-th derivative of atan(x) (n >= 1), where atan'(x) = (1 + x^2)^(-1).
    """
    assert order >= 1
    return _quadratic_power_derivate(
        tensor=tensor, constant=1, quadratic=1, exponent=-1, order=(order - 1)
    )


def asinh_derivate(tensor: Tensor, order: int) -> Tensor:
    """
    Returns the n-th derivative of asinh(x) (n >= 1), where asinh'(x) = (x^2 + 1)^(-1/2).
    """
    assert order >= 1
    return _quadratic_power_derivate(
        tensor=tensor, constant=1, quadratic=1, exponent=-0.5, order=(order - 1)
    )


def acosh_derivate(tensor: Tensor, order: int) -> Tensor:
    """
    Returns the n-th derivative of acosh(x) (n >= 1), where acosh'(x) = (x^2 - 1)^(-1/2).
    """
    assert order >= 1
    return _quadratic_power_derivate(
        tensor=tensor, constant=-1, quadratic=1, exponent=-0.5, order=(order - 1)
    )


def atanh_derivate(tensor: Tensor, order: int) -> Tensor:
    """
    Returns the n-th derivative of atanh(x) (n >= 1), where atanh'(x) = (1 - x^2)^(-1).
    """
    assert order >= 1
    return _quadratic_power_derivate(
        tensor=tensor, constant=1, quadratic=-1, exponent=-1, order=(order - 1)
    )


def atan2_derivate(input: Tensor, other: Tensor, order_0: int, order_1: int) -> Tensor:
    """
    Returns the derivative of atan2(y, x), differentiating `order_0` times with respect
    to y = `input` and `order_1` times with respect to x = `other`.

    Uses atan2(y, x) = Im(log(z)), with z = x + iy. Each derivative with respect to y
    adds a factor i to the n-th derivative of the logarithm:
      Im(i^order_0 * (-1)^(n-1) * (n-1)! * conj(z)^n / |z|^(2n))
    """
    order: int = order_0 + order_1
    assert order >= 1
    # powers of conj(z) / |z|^2, tracking real and imaginary parts
    squared_norm: Tensor = input**2 + other**2
    real_factor: Tensor = other / squared_norm
    imag_factor: Tensor = -input / squared_norm
    real: Tensor = real_factor
    imag: Tensor = imag_factor
    for n in range(1, order):
        real, imag = (
            -n * (real * real_factor - imag * imag_factor),
            -n * (real * imag_factor + imag * real_factor),
        )
    derivative: Union[None, Tensor] = None
    match order_0 % 4:
        case 0:
            derivative = imag
        case 1:
            derivative = real
        case 2:
            derivative = -imag
        case 3:
            derivative = -real
    assert derivative is not None
    return derivative
