# Standard Library dependencies
from typing import Callable, Tuple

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
from thoad.typing import Shape

device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


### EXPONENTIATION


def test_PowXBackward0() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    O: Tensor

    # Shape test
    X = torch.rand(size=(4, 6), requires_grad=True, device=device)
    O = torch.pow(input=X, exponent=3)
    backward(tensor=O, order=order, crossings=True)
    for i in range(order):
        assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))

    # First derivative vs torch.grad
    for exponent in [1, 0, -1, 1.5, -1.5]:
        X = torch.rand(size=(4, 6), requires_grad=True, device=device)
        O = torch.pow(input=X, exponent=exponent)
        O = O.sum() ** 2
        backward(tensor=O, order=1)
        O.backward()
        assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)

    # Second derivative
    X = torch.rand(size=(4, 6), requires_grad=True, device=device)
    O = torch.pow(input=X, exponent=3)
    O = O.sum() ** 2
    backward(tensor=O, order=2, crossings=True)

    def f(x_ref: Tensor) -> Tensor:
        return torch.pow(input=x_ref, exponent=3).sum() ** 2

    H: Tensor = torch.autograd.functional.hessian(f, X)
    assert torch.allclose(X.hgrad[1].flatten(), H.flatten(), atol=1e-4)


def test_PowXBackward1() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    Y: Tensor
    O: Tensor

    # Shape tests with different grad requirements
    X_shapes: list[Shape] = [(4, 6), (1, 6), (4, 1), (4, 6), (4, 6), (6,), (4, 6)]
    Y_shapes: list[Shape] = [(4, 6), (4, 6), (4, 6), (1, 6), (4, 1), (4, 6), (6,)]
    for reqx, reqy in [(True, True), (True, False), (False, True)]:
        for xs, ys in zip(X_shapes, Y_shapes):
            X = torch.rand(size=xs, requires_grad=reqx, device=device)
            Y = torch.rand(size=ys, requires_grad=reqy, device=device)
            O = torch.pow(input=X, exponent=Y)
            backward(tensor=O, order=order, crossings=True)
            for i in range(order):
                if reqx:
                    assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))
                if reqy:
                    assert Y.hgrad[i].shape == (O.numel(), *(Y.shape * (i + 1)))

    # First derivative vs torch.autograd
    for reqx, reqy in [(True, True), (True, False), (False, True)]:
        for xs, ys in zip(X_shapes, Y_shapes):
            X = torch.rand(size=(3, 4), requires_grad=reqx, device=device)
            Y = torch.rand(size=(3, 4), requires_grad=reqy, device=device)
            O = torch.pow(input=X, exponent=Y)
            O = O.sum() ** 2
            backward(tensor=O, order=order, crossings=True)
            O.backward()
            if reqx:
                assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)
            if reqy:
                assert torch.allclose(Y.hgrad[0].flatten(), Y.grad.flatten(), atol=1e-4)

    # Second derivatives including cross terms
    X = torch.rand(size=(4, 6), requires_grad=True, device=device)
    Y = torch.rand(size=(4, 6), requires_grad=True, device=device)
    O = torch.pow(input=X, exponent=Y)
    O = O.sum() ** 2
    ctrl = backward(tensor=O, order=2, crossings=True)

    def f(x_ref: Tensor, y_ref: Tensor) -> Tensor:
        return torch.pow(x_ref, y_ref).sum() ** 2

    full_hessian: Tuple[Tuple[Tensor, ...], ...] = torch.autograd.functional.hessian(
        f, (X, Y)
    )
    H00, _ = ctrl.fetch_hgrad([X, X], keep_batch=False)
    H01, _ = ctrl.fetch_hgrad([X, Y], keep_batch=False)
    H10, _ = ctrl.fetch_hgrad([Y, X], keep_batch=False)
    H11, _ = ctrl.fetch_hgrad([Y, Y], keep_batch=False)
    assert torch.allclose(H00.flatten(), full_hessian[0][0].flatten(), atol=1e-4)
    assert torch.allclose(H01.flatten(), full_hessian[0][1].flatten(), atol=1e-4)
    assert torch.allclose(H10.flatten(), full_hessian[1][0].flatten(), atol=1e-4)
    assert torch.allclose(H11.flatten(), full_hessian[1][1].flatten(), atol=1e-4)


def test_SqrtBackward0() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    O: Tensor

    # Shape test
    X = torch.rand(size=(4, 6), requires_grad=True, device=device)
    O = torch.sqrt(input=X)
    backward(tensor=O, order=order, crossings=True)
    for i in range(order):
        assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))

    # First derivative vs torch.grad
    X = torch.rand(size=(4, 6), requires_grad=True, device=device)
    O = torch.sqrt(input=X)
    O = O.sum() ** 2
    backward(tensor=O, order=order, crossings=True)
    O.backward()
    assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)

    # Second derivative vs hessian
    X = torch.rand(size=(4, 6), requires_grad=True, device=device)
    O = torch.sqrt(input=X)
    O = O.sum() ** 2
    backward(tensor=O, order=2, crossings=True)

    def g(x_ref: Tensor) -> Tensor:
        return torch.sqrt(x_ref).sum() ** 2

    H: Tensor = torch.autograd.functional.hessian(g, X)
    assert torch.allclose(X.hgrad[1].flatten(), H.flatten(), atol=1e-4)


def test_ExpXBackward0() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    O: Tensor

    # Shape test
    X = torch.rand(size=(4, 6), requires_grad=True, device=device)
    O = torch.exp(input=X)
    backward(tensor=O, order=order, crossings=True)
    for i in range(order):
        assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))

    # First derivative vs torch.grad
    X = torch.rand(size=(4, 6), requires_grad=True, device=device)
    O = torch.exp(input=X)
    O = O.sum() ** 2
    backward(tensor=O, order=order, crossings=True)
    O.backward()
    assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)

    # Second derivative vs hessian
    X = torch.rand(size=(4, 6), requires_grad=True, device=device)
    O = torch.exp(input=X)
    O = O.sum() ** 2
    backward(tensor=O, order=2, crossings=True)

    def f(x_ref: Tensor) -> Tensor:
        return torch.exp(x_ref).sum() ** 2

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
        (torch.exp2, C),
        (lambda x: torch.exp2(x).prod(), V),
    ],
)
def test_Exp2XBackward0(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input, order=4)


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: torch.ldexp(x, torch.tensor([1, 2, 3], device=device)), A),
        (lambda x: torch.ldexp(B, x), A),
        (lambda x: torch.ldexp(x, x), A),
    ],
)
def test_LdexpXBackward0(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)


def test_LdexpXBackward0_crossed() -> None:
    check_cross_derivatives(torch.ldexp, [A, V])


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: x**B, A[:, :1]),
        (lambda x: A**x, B[0]),
    ],
)
def test_PowXBackward1_broadcasting(
    function: Callable[[Tensor], Tensor], input: Tensor
) -> None:
    check_derivatives(function, input)


def test_square() -> None:
    check_derivatives(torch.square, C)


@pytest.mark.parametrize("exponent", [1, 2, 3])
def test_PowXBackward0_zeros(exponent: int) -> None:
    X: Tensor = torch.tensor([0.0, 1.0, -2.0], dtype=torch.float64, device=device)
    check_derivatives(
        lambda x: x**exponent,
        X,
        order=4,
        reference=lambda x: (x, x * x, x * x * x)[exponent - 1],
    )


def test_PowXBackward2() -> None:
    check_derivatives(lambda x: 2**x, C, order=4)
    check_derivatives(lambda x: torch.pow(0.5, x).prod(), V)
