# Standard Library dependencies
from typing import Callable, Tuple

# PyTorch dependencies
import pytest
import torch
import torch.nn.functional as F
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


### MULTIPLICATION


def test_DivXBackward0() -> None:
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
            O = torch.div(input=(X + 0.1), other=(Y + 0.1))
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
            O = torch.div(input=(X + 0.1), other=(Y + 0.1))
            O = O.sum() ** 2
            backward(tensor=O, order=1)
            O.backward()
            if reqx:
                assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)
            if reqy:
                assert torch.allclose(Y.hgrad[0].flatten(), Y.grad.flatten(), atol=1e-4)

    # Second derivatives including cross terms
    X = torch.rand(size=(4, 6), requires_grad=True, device=device)
    Y = torch.rand(size=(4, 6), requires_grad=True, device=device)
    O = torch.div(input=X, other=Y)
    O = O.sum() ** 2
    ctrl = backward(tensor=O, order=2, crossings=True)

    def f(a_ref: Tensor, b_ref: Tensor) -> Tensor:
        return (a_ref / b_ref).sum() ** 2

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


def test_MulXBackward0() -> None:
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
            O = torch.mul(input=X, other=Y)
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
            O = torch.mul(input=X, other=Y)
            O = O.sum() ** 2
            backward(tensor=O, order=1)
            O.backward()
            if reqx:
                assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)
            if reqy:
                assert torch.allclose(Y.hgrad[0].flatten(), Y.grad.flatten(), atol=1e-4)

    # Second derivatives including cross terms
    X = torch.rand(size=(4, 6), requires_grad=True, device=device)
    Y = torch.rand(size=(4, 6), requires_grad=True, device=device)
    O = X * Y
    O = O.sum() ** 2
    ctrl = backward(tensor=O, order=2, crossings=True)

    def f(a_ref: Tensor, b_ref: Tensor) -> Tensor:
        return (a_ref * b_ref).sum() ** 2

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


def test_ProdXBackward0() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    O: Tensor

    # Shape test (scalar output)
    X = torch.rand(size=(4, 6), requires_grad=True, device=device)
    O = X.prod()
    backward(tensor=O, order=order, crossings=True)
    for i in range(order):
        assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))

    # First derivative vs torch.grad
    X = torch.rand(size=(4, 6), requires_grad=True, device=device)
    O = X.prod() ** 2
    backward(tensor=O, order=1)
    O.backward()
    assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)

    # Second derivative
    X = torch.rand(size=(4, 6), requires_grad=True, device=device)
    O = X.prod() ** 2
    backward(tensor=O, order=2, crossings=True)

    def f(a_ref: Tensor) -> Tensor:
        return a_ref.prod() ** 2

    H: Tensor = torch.autograd.functional.hessian(f, X)
    assert torch.allclose(X.hgrad[1].flatten(), H.flatten(), atol=1e-4)


def test_ProdXBackward1() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    O: Tensor

    # Define test cases
    shapes: list[Shape] = [(2, 3, 4), (2, 1, 4)]
    dimensions: list[list[int]] = [
        [0, 1, 2, -1, -2, -3],
        [0, 1, 2, -1, -2, -3],
    ]

    # Shape test
    for shape, shape_dims in zip(shapes, dimensions):
        for dim in shape_dims:
            for keepdim in (False, True):
                X = torch.rand(size=shape, requires_grad=True, device=device)
                O = X.prod(dim=dim, keepdim=keepdim)
                backward(tensor=O, order=order, crossings=True)
                for i in range(order):
                    assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))

    # First derivative
    for shape, shape_dims in zip(shapes, dimensions):
        for dim in shape_dims:
            for keepdim in (False, True):
                X = torch.rand(size=shape, requires_grad=True, device=device)
                O = X.prod(dim=dim, keepdim=keepdim)
                O = O.sum() ** 2
                backward(tensor=O, order=order, crossings=True)
                O.backward()
                assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)

    # Second derivative
    X = torch.rand(size=(3, 4), requires_grad=True, device=device)
    O = X.prod(dim=1)
    O = O.sum() ** 2
    backward(tensor=O, order=2)

    def f(a_ref: Tensor) -> Tensor:
        return a_ref.prod(dim=1).sum() ** 2

    H: Tensor = torch.autograd.functional.hessian(f, X)
    assert torch.allclose(X.hgrad[1].flatten(), H.flatten(), atol=1e-4)


def test_MulXBackward1() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    Y: Tensor
    O: Tensor
    aux: Tensor
    ctrl: Controller

    # Shape test
    X = torch.randn(size=(4, 6), requires_grad=True, device=device)
    Y = torch.randn(size=(6, 4), requires_grad=True, device=device)
    aux = F.scaled_dot_product_attention(query=X, key=Y.T, value=Y.T)
    O = aux.grad_fn.next_functions[0][0].next_functions[0][0]._saved_self
    backward(tensor=O, order=order, crossings=True)
    for i in range(order):
        assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))

    # First derivative
    X = torch.randn(size=(4, 6), requires_grad=True, device=device)
    Y = torch.randn(size=(6, 4), requires_grad=True, device=device)
    aux = F.scaled_dot_product_attention(query=X, key=Y.T, value=Y.T)
    O = aux.grad_fn.next_functions[0][0].next_functions[0][0]._saved_self
    O = O.sum() ** 2
    backward(tensor=O, order=order, crossings=True)
    O.backward()
    assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)

    # Second derivative
    # X = torch.randn(size=(5, 4), requires_grad=True, device=device)
    X = torch.randn(size=(4, 6), requires_grad=True, device=device)
    Y = torch.randn(size=(6, 4), requires_grad=True, device=device)
    aux = F.scaled_dot_product_attention(query=X, key=Y.T, value=Y.T)
    O = aux.grad_fn.next_functions[0][0].next_functions[0][0]._saved_self
    O = O.sum()
    ctrl = backward(tensor=O, order=2, crossings=True)

    def f(x_ref: Tensor, y_ref: Tensor) -> Tensor:
        aux: Tensor
        aux = F.scaled_dot_product_attention(query=x_ref, key=y_ref.T, value=y_ref.T)
        O: Tensor = aux.grad_fn.next_functions[0][0].next_functions[0][0]._saved_self
        return O.sum()

    full_hessian: Tuple[Tuple[Tensor, ...], ...] = torch.autograd.functional.hessian(
        f, (X, Y)
    )
    H00: Tensor
    H00, _ = ctrl.fetch_hgrad([X, X], keep_batch=False)
    assert torch.allclose(H00.flatten(), full_hessian[0][0].flatten(), atol=1e-4)


### COMPARISON WITH NESTED JACREV

A: Tensor = rand(2, 3, seed=1)
B: Tensor = rand(2, 3, seed=2)
C: Tensor = rand(2, 3, low=-1.7, high=1.7, seed=3)
S: Tensor = rand(3, 3, seed=4)
V: Tensor = rand(3, seed=5)


def _product(x: Tensor) -> Tensor:
    # product of the slices of a tensor that is differentiable for any value
    output: Tensor = torch.ones_like(x[0])
    for row in x:
        output = output * row
    return output


@pytest.mark.parametrize(
    "function, input",
    [
        (torch.prod, A * (A > 0.5)),
        (torch.prod, torch.zeros_like(V)),
        (torch.prod, V * torch.tensor([1.0, 0.0, 1.0], device=device)),
    ],
)
def test_ProdXBackward0_zeros(
    function: Callable[[Tensor], Tensor], input: Tensor
) -> None:
    check_derivatives(function, input, reference=lambda x: _product(x.flatten()))


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: torch.prod(x, dim=1), C),
        (lambda x: torch.prod(x, dim=0, keepdim=True), C),
    ],
)
def test_ProdXBackward1(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: torch.cumprod(x, dim=1), C),
        (lambda x: torch.cumprod(x, dim=0) ** 2, C),
        (lambda x: x * torch.cumprod(x, dim=-1), A),
    ],
)
def test_CumprodXBackward0(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)


@pytest.mark.parametrize("zeros", [[0], [1], [0, 2], [0, 1, 2]])
def test_CumprodXBackward0_zeros(zeros: list[int]) -> None:
    X: Tensor = C.clone()
    X[:, zeros] = 0.0

    def reference(x: Tensor) -> Tensor:
        return torch.stack([_product(x[:, :i].T) for i in range(1, 4)], dim=1)

    check_derivatives(lambda x: torch.cumprod(x, dim=1), X, reference=reference)


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: torch.cross(x, B, dim=1), A),
        (lambda x: torch.linalg.cross(B, x) ** 2, A),
        (lambda x: torch.linalg.cross(x, x**2, dim=0), S),
        (lambda x: torch.linalg.cross(x, V.view(1, 3)), A),
        (lambda x: torch.linalg.cross(B, x), V.view(1, 3)),
    ],
)
def test_LinalgCrossXBackward0(
    function: Callable[[Tensor], Tensor], input: Tensor
) -> None:
    check_derivatives(function, input)


def test_LinalgCrossXBackward0_crossed() -> None:
    check_cross_derivatives(torch.linalg.cross, [A, B])


def test_DivXBackward1() -> None:
    check_derivatives(lambda x: F.cross_entropy(x, B), A)


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: B / x, A[:, :1]),
        (lambda x: x / x.sum(dim=1, keepdim=True), A),
    ],
)
def test_DivXBackward0_broadcasting(
    function: Callable[[Tensor], Tensor], input: Tensor
) -> None:
    check_derivatives(function, input)


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: torch.kron(x, A), S),
        (lambda x: torch.kron(A, x) ** 2, V),
    ],
)
def test_kron(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input, order=2)


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: torch.outer(x, x), V),
        (lambda x: torch.outer(V, x) ** 2, A[0]),
    ],
)
def test_outer(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)
