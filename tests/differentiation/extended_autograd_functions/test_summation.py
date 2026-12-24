# Standard Library dependencies
from typing import Callable, Tuple, Union

# PyTorch dependencies
import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

# Internal dependencies
from thoad import Controller, backward
from tests.differentiation.utils import (
    check_derivatives,
    rand,
)
from thoad.typing import Shape

device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


### SUMMATION


def test_AddXBackward0() -> None:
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
            O = torch.add(input=X, other=Y)
            backward(tensor=O, order=order, crossings=True)
            for i in range(order):
                if reqx:
                    assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))
                if reqy:
                    assert Y.hgrad[i].shape == (O.numel(), *(Y.shape * (i + 1)))

    # First derivative vs torch.autograd
    for reqx, reqy in [(True, True), (True, False), (False, True)]:
        for xs, ys in zip(X_shapes, Y_shapes):
            for alpha in [1.0, 0.5]:
                X = torch.rand(size=(3, 4), requires_grad=reqx, device=device)
                Y = torch.rand(size=(3, 4), requires_grad=reqy, device=device)
                O = torch.add(input=X, other=Y)
                O = O.sum() ** 2
                backward(tensor=O, order=1)
                O.backward()
                if reqx:
                    assert torch.allclose(
                        X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4
                    )
                if reqy:
                    assert torch.allclose(
                        Y.hgrad[0].flatten(), Y.grad.flatten(), atol=1e-4
                    )

    # Second derivative: no cross term for addition (Hessian zero)
    X = torch.rand(size=(4, 6), requires_grad=True, device=device)
    Y = torch.rand(size=(4, 6), requires_grad=True, device=device)
    O = torch.add(input=X, other=Y)
    O = O.sum() ** 2
    ctrl = backward(tensor=O, order=2, crossings=True)

    def f(a_ref: Tensor, b_ref: Tensor) -> Tensor:
        return (a_ref + b_ref).sum() ** 2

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


def test_SubXBackward0() -> None:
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
            O = torch.sub(input=X, other=Y)
            backward(tensor=O, order=order, crossings=True)
            for i in range(order):
                if reqx:
                    assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))
                if reqy:
                    assert Y.hgrad[i].shape == (O.numel(), *(Y.shape * (i + 1)))

    # First derivative vs torch.autograd
    for reqx, reqy in [(True, True), (True, False), (False, True)]:
        for xs, ys in zip(X_shapes, Y_shapes):
            for alpha in [1.0, 0.5]:
                X = torch.rand(size=(3, 4), requires_grad=reqx, device=device)
                Y = torch.rand(size=(3, 4), requires_grad=reqy, device=device)
                O = torch.sub(input=X, other=Y)
                O = O.sum() ** 2
                backward(tensor=O, order=1)
                O.backward()
                if reqx:
                    assert torch.allclose(
                        X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4
                    )
                if reqy:
                    assert torch.allclose(
                        Y.hgrad[0].flatten(), Y.grad.flatten(), atol=1e-4
                    )

    # Second derivative: no cross term for addition (Hessian zero)
    X = torch.rand(size=(4, 6), requires_grad=True, device=device)
    Y = torch.rand(size=(4, 6), requires_grad=True, device=device)
    O = torch.sub(input=X, other=Y)
    O = O.sum() ** 2
    ctrl = backward(tensor=O, order=2, crossings=True)

    def f(a_ref: Tensor, b_ref: Tensor) -> Tensor:
        return (a_ref - b_ref).sum() ** 2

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


def test_SumXBackward0() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    O: Tensor

    # Shape test: sum over all elements
    X = torch.rand(size=(3, 4, 5), requires_grad=True, device=device)
    O = X.sum()
    backward(tensor=O, order=order, crossings=True)
    for i in range(order):
        assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))

    # First derivative vs torch.autograd
    X = torch.rand(size=(3, 4, 5), requires_grad=True, device=device)
    O = X
    O = O.sum() ** 2
    backward(tensor=O, order=order, crossings=True)
    O.backward()
    assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)

    # Second derivative
    X = torch.rand(size=(5, 4), requires_grad=True, device=device)
    O = X
    O = O.sum() ** 2
    backward(tensor=O, order=2, crossings=True)

    def f(x_ref: Tensor) -> Tensor:
        return x_ref.sum() ** 2

    H: Tensor = torch.autograd.functional.hessian(f, X)
    assert torch.allclose(X.hgrad[1].flatten(), H.flatten(), atol=1e-4)


def test_SumXBackward1() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    O: Tensor

    # Define test cases
    shapes: list[Shape] = [(4,), (4, 6), (2, 4, 6)]
    dims: list[list[Union[int, Tuple[int, ...]]]] = [
        [0, -1, (0,), (-1,)],
        [0, 1, -1, -2, (0, -1), (-1, 0), (1, -2), (-2, 1)],
        [0, 1, 2, -2],
    ]

    # Shape test
    for shape, shape_dims in zip(shapes, dims):
        for dim in shape_dims:
            for keepdim in (False, True):
                X = torch.rand(size=shape, requires_grad=True, device=device)
                O = X.sum(dim=dim, keepdim=keepdim)
                backward(tensor=O, order=order, crossings=True)
                for i in range(order):
                    assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))

    # First derivative
    for shape, shape_dims in zip(shapes, dims):
        for dim in shape_dims:
            for keepdim in (False, True):
                X = torch.rand(size=shape, requires_grad=True, device=device)
                O = X.sum(dim=dim, keepdim=keepdim)
                O = O.sum() ** 2
                backward(tensor=O, order=order, crossings=True)
                O.backward()
                assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)

    # Second derivative
    X = torch.rand(size=(5, 4), requires_grad=True, device=device)
    O = X.sum(dim=1)
    O = O.sum() ** 2
    backward(tensor=O, order=2, crossings=True)

    def f(x_ref: Tensor) -> Tensor:
        return x_ref.sum(dim=1).sum() ** 2

    H: Tensor = torch.autograd.functional.hessian(f, X)
    assert torch.allclose(X.hgrad[1].flatten(), H.flatten(), atol=1e-4)


### COMPARISON WITH NESTED JACREV

A: Tensor = rand(2, 3, seed=1)
B: Tensor = rand(2, 3, seed=2)
S: Tensor = rand(3, 3, seed=4)


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: torch.cumsum(x, dim=1) ** 3, A),
        (lambda x: torch.cumsum(x, dim=0) ** 3, A),
        (lambda x: torch.cumsum(x**3, dim=-1), A),
        (lambda x: (x * torch.cumsum(x, dim=1)).sum(dim=0), A),
    ],
)
def test_CumsumXBackward0(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: torch.trace(x) ** 3, S),
        (lambda x: torch.trace(x @ x @ x), S),
        (lambda x: torch.trace(x**3), A),
    ],
)
def test_TraceXBackward0(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)


def test_AddXBackward1() -> None:
    check_derivatives(lambda x: F.pairwise_distance(x, B, eps=0.1), A)


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: (1 - x) ** 3, A),
        (lambda x: x * (1 - x), A),
        (lambda x: (x - 1) ** 3, A),
        (lambda x: torch.rsub(x, 2.0, alpha=3.0) ** 3, A),
        (lambda x: ((1 - x) @ (2 - x).T).exp(), A[:, :2]),
    ],
)
def test_RsubXBackward1(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)
