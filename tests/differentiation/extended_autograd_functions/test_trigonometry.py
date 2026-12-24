# Standard Library dependencies
from typing import Callable

# PyTorch dependencies
import pytest
import torch
from torch import Tensor

# Internal dependencies
from thoad import Controller, backward
from tests.differentiation.utils import (
    check_cross_derivatives,
    check_derivatives,
    rand,
)

device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


### TRIGONOMETRY


def test_SinXBackward0() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    O: Tensor

    # Shape test
    X = torch.rand(size=(5, 4), requires_grad=True, device=device)
    O = torch.sin(input=X)
    backward(tensor=O, order=order, crossings=True)
    for i in range(order):
        assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))

    # First derivative vs torch.autograd
    X = torch.rand(size=(5, 4), requires_grad=True, device=device)
    O = torch.sin(input=X)
    O = O.sum() ** 2
    backward(tensor=O, order=order, crossings=True)
    O.backward()
    assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)

    # Second derivative
    X = torch.rand(size=(5, 4), requires_grad=True, device=device)
    O = torch.sin(input=X)
    O = O.sum() ** 2
    backward(tensor=O, order=2, crossings=True)

    def f(x_ref: Tensor) -> Tensor:
        return torch.sin(x_ref).sum() ** 2

    H: Tensor = torch.autograd.functional.hessian(f, X)
    assert torch.allclose(X.hgrad[1].flatten(), H.flatten(), atol=1e-4)


def test_CosXBackward0() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    O: Tensor

    # Shape test
    X = torch.rand(size=(5, 4), requires_grad=True, device=device)
    O = torch.cos(input=X)
    backward(tensor=O, order=order, crossings=True)
    for i in range(order):
        assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))

    # First derivative
    X = torch.rand(size=(5, 4), requires_grad=True, device=device)
    O = torch.cos(input=X)
    O = O.sum() ** 2
    backward(tensor=O, order=order, crossings=True)
    O.backward()
    assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)

    # Second derivative
    X = torch.rand(size=(5, 4), requires_grad=True, device=device)
    O = torch.cos(input=X)
    O = O.sum() ** 2
    backward(tensor=O, order=2, crossings=True)

    def f(x_ref: Tensor) -> Tensor:
        return torch.cos(x_ref).sum() ** 2

    H: Tensor = torch.autograd.functional.hessian(f, X)
    assert torch.allclose(X.hgrad[1].flatten(), H.flatten(), atol=1e-4)


def test_TanXBackward0() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    O: Tensor

    # Shape test
    X = torch.rand(size=(5, 4), requires_grad=True, device=device)
    O = torch.tan(input=X)
    backward(tensor=O, order=order, crossings=True)
    for i in range(order):
        assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))

    # First derivative
    X = torch.rand(size=(5, 4), requires_grad=True, device=device)
    O = torch.tan(input=X)
    O = O.sum() ** 2
    backward(tensor=O, order=order, crossings=True)
    O.backward()
    assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)

    # Second derivative
    X = torch.rand(size=(5, 4), requires_grad=True, device=device)
    O = torch.tan(input=X)
    O = O.sum() ** 2
    backward(tensor=O, order=2, crossings=True)

    def f(x_ref: Tensor) -> Tensor:
        return torch.tan(x_ref).sum() ** 2

    H: Tensor = torch.autograd.functional.hessian(f, X)
    assert torch.allclose(X.hgrad[1].flatten(), H.flatten(), atol=1e-4)


def test_SinhXBackward0() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    O: Tensor

    # Shape test
    X = torch.rand(size=(5, 4), requires_grad=True, device=device)
    O = torch.sinh(input=X)
    backward(tensor=O, order=order, crossings=True)
    for i in range(order):
        assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))

    # First derivative
    X = torch.rand(size=(5, 4), requires_grad=True, device=device)
    O = torch.sinh(input=X)
    O = O.sum() ** 2
    backward(tensor=O, order=order, crossings=True)
    O.backward()
    assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)

    # Second derivative
    X = torch.rand(size=(5, 4), requires_grad=True, device=device)
    O = torch.sinh(input=X)
    O = O.sum() ** 2
    backward(tensor=O, order=2, crossings=True)

    def f(x_ref: Tensor) -> Tensor:
        return torch.sinh(x_ref).sum() ** 2

    H: Tensor = torch.autograd.functional.hessian(f, X)
    assert torch.allclose(X.hgrad[1].flatten(), H.flatten(), atol=1e-4)


def test_CoshXBackward0() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    O: Tensor

    # Shape test
    X = torch.rand(size=(5, 4), requires_grad=True, device=device)
    O = torch.cosh(input=X)
    backward(tensor=O, order=order, crossings=True)
    for i in range(order):
        assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))

    # First derivative
    X = torch.rand(size=(5, 4), requires_grad=True, device=device)
    O = torch.cosh(input=X)
    O = O.sum() ** 2
    backward(tensor=O, order=order, crossings=True)
    O.backward()
    assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)

    # Second derivative
    X = torch.rand(size=(5, 4), requires_grad=True, device=device)
    O = torch.cosh(input=X)
    O = O.sum() ** 2
    backward(tensor=O, order=2, crossings=True)

    def f(x_ref: Tensor) -> Tensor:
        return torch.cosh(x_ref).sum() ** 2

    H: Tensor = torch.autograd.functional.hessian(f, X)
    assert torch.allclose(X.hgrad[1].flatten(), H.flatten(), atol=1e-4)


def test_TanhXBackward0() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    O: Tensor

    # Shape test
    X = torch.rand(size=(5, 4), requires_grad=True, device=device)
    O = torch.tanh(input=X)
    backward(tensor=O, order=order, crossings=True)
    for i in range(order):
        assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))

    # First derivative
    X = torch.rand(size=(5, 4), requires_grad=True, device=device)
    O = torch.tanh(input=X)
    O = O.sum() ** 2
    backward(tensor=O, order=order, crossings=True)
    O.backward()
    assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)

    # Second derivative
    X = torch.rand(size=(5, 4), requires_grad=True, device=device)
    O = torch.tanh(input=X)
    O = O.sum() ** 2
    backward(tensor=O, order=2, crossings=True)

    def f(x_ref: Tensor) -> Tensor:
        return torch.tanh(x_ref).sum() ** 2

    H: Tensor = torch.autograd.functional.hessian(f, X)
    assert torch.allclose(X.hgrad[1].flatten(), H.flatten(), atol=1e-4)


### COMPARISON WITH NESTED JACREV

A: Tensor = rand(2, 3, seed=1)
B: Tensor = rand(2, 3, seed=2)
C: Tensor = rand(2, 3, low=-1.7, high=1.7, seed=3)
V: Tensor = rand(3, seed=5)


@pytest.mark.parametrize(
    "function, input",
    [
        (torch.acos, C / 2),
        (lambda x: torch.acos(x).prod(), C[0] / 2),
    ],
)
def test_AcosXBackward0(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input, order=4)


@pytest.mark.parametrize(
    "function, input",
    [
        (torch.asin, C / 2),
        (lambda x: torch.asin(x).prod(), C[0] / 2),
    ],
)
def test_AsinXBackward0(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input, order=4)


@pytest.mark.parametrize(
    "function, input",
    [
        (torch.atanh, C / 2),
        (lambda x: torch.atanh(x).prod(), C[0] / 2),
    ],
)
def test_AtanhXBackward0(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input, order=4)


@pytest.mark.parametrize(
    "function, input",
    [
        (torch.asinh, C),
        (lambda x: torch.asinh(x).prod(), C[0]),
    ],
)
def test_AsinhXBackward0(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input, order=4)


@pytest.mark.parametrize(
    "function, input",
    [
        (torch.atan, C),
        (lambda x: torch.atan(x).prod(), C[0]),
    ],
)
def test_AtanXBackward0(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input, order=4)


def test_AcoshXBackward0() -> None:
    check_derivatives(torch.acosh, 1.5 + A, order=4)


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: torch.atan2(x, B), C),
        (lambda x: torch.atan2(B, x), C),
        (lambda x: torch.atan2(x, x**2 - 1), C),
        (lambda x: torch.atan2(x, B), V),
    ],
)
def test_Atan2XBackward0(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)


def test_Atan2XBackward0_crossed() -> None:
    check_cross_derivatives(torch.atan2, [C, V])


def test_Deg2RadXBackward0() -> None:
    check_derivatives(lambda x: torch.deg2rad(x) ** 2, A)


def test_Rad2DegXBackward0() -> None:
    check_derivatives(lambda x: torch.rad2deg(x).sin(), A / 60, atol=1e-6)
