# Standard Library dependencies
from typing import Callable, Tuple, Union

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


### MORE MATH


def test_AbsXBackward0() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    O: Tensor

    # Shape test
    X = torch.randn(size=(3, 4), requires_grad=True, device=device)
    O = torch.abs(input=X)
    backward(tensor=O, order=order, crossings=True)
    for i in range(order):
        assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))

    # First derivative
    X = torch.randn(size=(3, 4), requires_grad=True, device=device)
    O = torch.abs(input=X)
    O = O.sum() ** 2
    backward(tensor=O, order=order, crossings=True)
    O.backward()
    assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)

    # Second derivative
    X = torch.randn(size=(3, 4), requires_grad=True, device=device)
    O = torch.abs(input=X)
    O = O.sum() ** 2
    backward(tensor=O, order=2, crossings=True)

    def f(x_ref: Tensor) -> Tensor:
        return torch.abs(x_ref).sum() ** 2

    H: Tensor = torch.autograd.functional.hessian(f, X)
    assert torch.allclose(X.hgrad[1].flatten(), H.flatten(), atol=1e-4)


def test_LogXBackward0() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    O: Tensor

    # Shape test
    X = torch.rand(size=(3, 4), requires_grad=True, device=device)
    O = torch.log(input=(X + 0.1))
    backward(tensor=O, order=order, crossings=True)
    for i in range(order):
        assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))

    # First derivative
    X = torch.rand(size=(3, 4), requires_grad=True, device=device)
    O = torch.log(input=(X + 0.1))
    O = O.sum() ** 2
    backward(tensor=O, order=order, crossings=True)
    O.backward()
    assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)

    # Second derivative
    X = torch.rand(size=(3, 4), requires_grad=True, device=device)
    O = torch.log(input=(X + 0.1))
    O = O.sum() ** 2
    backward(tensor=O, order=2, crossings=True)

    def f(x_ref: Tensor) -> Tensor:
        return torch.log(input=(x_ref + 0.1)).sum() ** 2

    H: Tensor = torch.autograd.functional.hessian(f, X)
    assert torch.allclose(X.hgrad[1].flatten(), H.flatten(), atol=1e-4)


def test_Log2XBackward0() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    O: Tensor

    # Shape test
    X = torch.rand(size=(3, 4), requires_grad=True, device=device)
    O = torch.log2(input=(X + 0.1))
    backward(tensor=O, order=order, crossings=True)
    for i in range(order):
        assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))

    # First derivative
    X = torch.rand(size=(3, 4), requires_grad=True, device=device)
    O = torch.log2(input=(X + 0.1))
    O = O.sum() ** 2
    backward(tensor=O, order=order, crossings=True)
    O.backward()
    assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)

    # Second derivative
    X = torch.rand(size=(3, 4), requires_grad=True, device=device)
    O = torch.log2(input=(X + 0.1))
    O = O.sum() ** 2
    backward(tensor=O, order=2, crossings=True)

    def f(x_ref: Tensor) -> Tensor:
        return torch.log2(input=(x_ref + 0.1)).sum() ** 2

    H: Tensor = torch.autograd.functional.hessian(f, X)
    assert torch.allclose(X.hgrad[1].flatten(), H.flatten(), atol=1e-4)


def test_Log10XBackward0() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    O: Tensor

    # Shape test
    X = torch.rand(size=(3, 4), requires_grad=True, device=device)
    O = torch.log10(input=(X + 0.1))
    backward(tensor=O, order=order, crossings=True)
    for i in range(order):
        assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))

    # First derivative
    X = torch.rand(size=(3, 4), requires_grad=True, device=device)
    O = torch.log10(input=(X + 0.1))
    O = O.sum() ** 2
    backward(tensor=O, order=order, crossings=True)
    O.backward()
    assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)

    # Second derivative
    X = torch.rand(size=(3, 4), requires_grad=True, device=device)
    O = torch.log10(input=(X + 0.1))
    O = O.sum() ** 2
    backward(tensor=O, order=2, crossings=True)

    def f(x_ref: Tensor) -> Tensor:
        return torch.log10(input=(x_ref + 0.1)).sum() ** 2

    H: Tensor = torch.autograd.functional.hessian(f, X)
    assert torch.allclose(X.hgrad[1].flatten(), H.flatten(), atol=1e-4)


def test_MaxXBackward0() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    O: Tensor

    # Define test cases
    shapes: list[Shape] = [(4,), (4, 6), (2, 4, 6)]
    dims: list[list[Union[int, Tuple[int, ...]]]] = [
        [0, -1],
        [
            0,
            1,
            -1,
            -2,
        ],
        [0, 1, 2, -2],
    ]

    # Shape test
    for shape, shape_dims in zip(shapes, dims):
        for dim in shape_dims:
            for keepdim in (False, True):
                X = torch.randn(size=shape, requires_grad=True, device=device)
                O = X.max(dim=dim, keepdim=keepdim)[0]
                backward(tensor=O, order=order, crossings=True)
                for i in range(order):
                    assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))

    # First derivative
    for shape, shape_dims in zip(shapes, dims):
        for dim in shape_dims:
            for keepdim in (False, True):
                X = torch.randn(size=shape, requires_grad=True, device=device)
                O = X.max(dim=dim, keepdim=keepdim)[0]
                O = O.sum() ** 2
                backward(tensor=O, order=order, crossings=True)
                O.backward()
                assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)

    # Second derivative zero
    X = torch.randn(size=(2, 3, 4), requires_grad=True, device=device)
    O = X.max(dim=1)[0]
    O = O.sum() ** 2
    backward(tensor=O, order=2, crossings=True)

    def f(x_ref: Tensor) -> Tensor:
        return x_ref.max(dim=1)[0].sum() ** 2

    H: Tensor = torch.autograd.functional.hessian(f, X)
    assert torch.allclose(X.hgrad[1].flatten(), H.flatten(), atol=1e-4)


def test_MaxXBackward1() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    O: Tensor

    # Shape test
    X = torch.randn(size=(2, 3, 4), requires_grad=True, device=device)
    O = torch.max(input=X)
    backward(tensor=O, order=order, crossings=True)
    for i in range(order):
        assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))

    # First derivative
    X = torch.randn(size=(2, 3, 4), requires_grad=True, device=device)
    O = torch.max(input=X)
    O = O.sum() ** 2
    backward(tensor=O, order=1)
    O.backward()
    assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)

    # Second derivative zero
    X = torch.randn(size=(2, 3), requires_grad=True, device=device)
    O = torch.max(input=X)
    O = O.sum() ** 2
    backward(tensor=O, order=2, crossings=True)

    def f(x_ref: Tensor) -> Tensor:
        return torch.max(input=x_ref).sum() ** 2

    H: Tensor = torch.autograd.functional.hessian(f, X)
    assert torch.allclose(X.hgrad[1].flatten(), H.flatten(), atol=1e-4)


def test_MaximumXBackward0() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    Y: Tensor
    O: Tensor

    # Shape tests with different grad requirements
    X_shapes: list[Shape] = [(2, 3), (1, 3), (2, 1), (2, 3), (2, 3), (3,), (2, 3)]
    Y_shapes: list[Shape] = [(2, 3), (2, 3), (2, 3), (1, 3), (2, 1), (2, 3), (3,)]
    for reqx, reqy in [(True, True), (True, False), (False, True)]:
        for xs, ys in zip(X_shapes, Y_shapes):
            X = torch.rand(size=xs, requires_grad=reqx, device=device)
            Y = torch.rand(size=ys, requires_grad=reqy, device=device)
            O = torch.maximum(input=X, other=Y)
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
            O = torch.maximum(input=X, other=Y)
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
    O = torch.maximum(input=X, other=Y)
    O = O.sum() ** 2
    ctrl = backward(tensor=O, order=2, crossings=True)

    def f(a_ref: Tensor, b_ref: Tensor) -> Tensor:
        return torch.maximum(input=a_ref, other=b_ref).sum() ** 2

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


def test_MinXBackward0() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    O: Tensor

    # Define test cases
    shapes: list[Shape] = [(4,), (4, 6), (2, 4, 6)]
    dims: list[list[Union[int, Tuple[int, ...]]]] = [
        [0, -1],
        [
            0,
            1,
            -1,
            -2,
        ],
        [0, 1, 2, -2],
    ]

    # Shape test
    for shape, shape_dims in zip(shapes, dims):
        for dim in shape_dims:
            for keepdim in (False, True):
                X = torch.randn(size=shape, requires_grad=True, device=device)
                O = X.min(dim=dim, keepdim=keepdim)[0]
                backward(tensor=O, order=order, crossings=True)
                for i in range(order):
                    assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))

    # First derivative
    for shape, shape_dims in zip(shapes, dims):
        for dim in shape_dims:
            for keepdim in (False, True):
                X = torch.randn(size=shape, requires_grad=True, device=device)
                O = X.min(dim=dim, keepdim=keepdim)[0]
                O = O.sum() ** 2
                backward(tensor=O, order=order, crossings=True)
                O.backward()
                assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)

    # Second derivative zero
    X = torch.randn(size=(2, 3, 4), requires_grad=True, device=device)
    O = X.min(dim=1)[0]
    O = O.sum() ** 2
    backward(tensor=O, order=2, crossings=True)

    def f(x_ref: Tensor) -> Tensor:
        return x_ref.min(dim=1)[0].sum() ** 2

    H: Tensor = torch.autograd.functional.hessian(f, X)
    assert torch.allclose(X.hgrad[1].flatten(), H.flatten(), atol=1e-4)


def test_MinXBackward1() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    O: Tensor

    # Shape test
    X = torch.randn(size=(2, 3, 4), requires_grad=True, device=device)
    O = torch.min(input=X)
    backward(tensor=O, order=order, crossings=True)
    for i in range(order):
        assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))

    # First derivative
    X = torch.randn(size=(2, 3, 4), requires_grad=True, device=device)
    O = torch.min(input=X)
    O = O.sum() ** 2
    backward(tensor=O, order=1)
    O.backward()
    assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)

    # Second derivative zero
    X = torch.randn(size=(2, 3), requires_grad=True, device=device)
    O = torch.min(input=X)
    O = O.sum() ** 2
    backward(tensor=O, order=2, crossings=True)

    def f(x_ref: Tensor) -> Tensor:
        return torch.min(input=x_ref).sum() ** 2

    H: Tensor = torch.autograd.functional.hessian(f, X)
    assert torch.allclose(X.hgrad[1].flatten(), H.flatten(), atol=1e-4)


def test_MinimumXBackward0() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    Y: Tensor
    O: Tensor

    # Shape tests with different grad requirements
    X_shapes: list[Shape] = [(2, 3), (1, 3), (2, 1), (2, 3), (2, 3), (3,), (2, 3)]
    Y_shapes: list[Shape] = [(2, 3), (2, 3), (2, 3), (1, 3), (2, 1), (2, 3), (3,)]
    for reqx, reqy in [(True, True), (True, False), (False, True)]:
        for xs, ys in zip(X_shapes, Y_shapes):
            X = torch.rand(size=xs, requires_grad=reqx, device=device)
            Y = torch.rand(size=ys, requires_grad=reqy, device=device)
            O = torch.minimum(input=X, other=Y)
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
            O = torch.minimum(input=X, other=Y)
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
    O = torch.minimum(input=X, other=Y)
    O = O.sum() ** 2
    ctrl = backward(tensor=O, order=2, crossings=True)

    def f(a_ref: Tensor, b_ref: Tensor) -> Tensor:
        return torch.minimum(input=a_ref, other=b_ref).sum() ** 2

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


def test_MeanXBackward0() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    O: Tensor

    # Shape test
    X = torch.randn(size=(2, 3, 4), requires_grad=True, device=device)
    O = X.mean()
    backward(tensor=O, order=order, crossings=True)
    for i in range(order):
        assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))

    # First derivative
    X = torch.randn(size=(2, 3, 4), requires_grad=True, device=device)
    O = X.mean()
    O = O.sum() ** 2
    backward(tensor=O, order=1)
    O.backward()
    assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)

    # Second derivative zero
    X = torch.randn(size=(2, 3), requires_grad=True, device=device)
    O = X.mean()
    O = O.sum() ** 2
    backward(tensor=O, order=2, crossings=True)

    def f(x_ref: Tensor) -> Tensor:
        return x_ref.mean().sum() ** 2

    H: Tensor = torch.autograd.functional.hessian(f, X)
    assert torch.allclose(X.hgrad[1].flatten(), H.flatten(), atol=1e-4)


def test_MeanXBackward1() -> None:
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
                X = torch.randn(size=shape, requires_grad=True, device=device)
                O = X.mean(dim=dim, keepdim=keepdim)
                backward(tensor=O, order=order, crossings=True)
                for i in range(order):
                    assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))

    # First derivative
    for shape, shape_dims in zip(shapes, dims):
        for dim in shape_dims:
            for keepdim in (False, True):
                X = torch.randn(size=shape, requires_grad=True, device=device)
                O = X.mean(dim=dim, keepdim=keepdim)
                O = O.sum() ** 2
                backward(tensor=O, order=order, crossings=True)
                O.backward()
                assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)

    # Second derivative zero
    X = torch.randn(size=(2, 3, 4), requires_grad=True, device=device)
    O = X.mean(dim=1)
    O = O.sum() ** 2
    backward(tensor=O, order=2, crossings=True)

    def f(x_ref: Tensor) -> Tensor:
        return x_ref.mean(dim=1).sum() ** 2

    H: Tensor = torch.autograd.functional.hessian(f, X)
    assert torch.allclose(X.hgrad[1].flatten(), H.flatten(), atol=1e-4)


def test_NegXBackward0() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    O: Tensor

    # Shape test
    X = torch.randn(size=(3, 4), requires_grad=True, device=device)
    O = -X
    backward(tensor=O, order=order, crossings=True)
    for i in range(order):
        assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))

    # First derivative
    X = torch.randn(size=(3, 4), requires_grad=True, device=device)
    O = -X
    O = O.sum() ** 2
    backward(tensor=O, order=order, crossings=True)
    O.backward()
    assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)

    # Second derivative
    X = torch.randn(size=(3, 4), requires_grad=True, device=device)
    O = -X
    O = O.sum() ** 2
    backward(tensor=O, order=2, crossings=True)

    def f(x_ref: Tensor) -> Tensor:
        return (-x_ref).sum() ** 2

    H: Tensor = torch.autograd.functional.hessian(f, X)
    assert torch.allclose(X.hgrad[1].flatten(), H.flatten(), atol=1e-4)


def test_SigmoidXBackward0() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    O: Tensor

    # Shape test
    X = torch.randn(size=(3, 4), requires_grad=True, device=device)
    O = torch.sigmoid(input=X)
    backward(tensor=O, order=order, crossings=True)
    for i in range(order):
        assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))

    # First derivative
    X = torch.randn(size=(3, 4), requires_grad=True, device=device)
    O = torch.sigmoid(input=X)
    O = O.sum() ** 2
    backward(tensor=O, order=order, crossings=True)
    O.backward()
    assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)

    # Second derivative
    X = torch.randn(size=(3, 4), requires_grad=True, device=device)
    O = torch.sigmoid(input=X)
    O = O.sum() ** 2
    backward(tensor=O, order=2, crossings=True)

    def f(x_ref: Tensor) -> Tensor:
        return torch.sigmoid(x_ref).sum() ** 2

    H: Tensor = torch.autograd.functional.hessian(f, X)
    assert torch.allclose(X.hgrad[1].flatten(), H.flatten(), atol=1e-4)


def test_XlogyXBackward0() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    Y: Tensor
    O: Tensor

    # Shape tests with different grad requirements
    X_shapes: list[Shape] = [(2, 3), (1, 3), (2, 1), (2, 3), (2, 3), (3,), (2, 3)]
    Y_shapes: list[Shape] = [(2, 3), (2, 3), (2, 3), (1, 3), (2, 1), (2, 3), (3,)]
    for reqx, reqy in [(True, True), (True, False), (False, True)]:
        for xs, ys in zip(X_shapes, Y_shapes):
            X = torch.rand(size=xs, requires_grad=reqx, device=device)
            Y = torch.rand(size=ys, requires_grad=reqy, device=device)
            O = torch.special.xlogy(input=(X + 0.1), other=(Y + 0.1))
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
            O = torch.special.xlogy(input=(X + 0.1), other=(Y + 0.1))
            O = O.sum() ** 2
            backward(tensor=O, order=order, crossings=True)
            O.backward()
            if reqx:
                assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)
            if reqy:
                assert torch.allclose(Y.hgrad[0].flatten(), Y.grad.flatten(), atol=1e-4)

    # Second derivatives only if both grads active
    X = torch.rand(size=(3, 4), requires_grad=True, device=device)
    Y = torch.rand(size=(3, 4), requires_grad=True, device=device)
    O = torch.special.xlogy(input=(X + 0.1), other=(Y + 0.1))
    O = O.sum() ** 2
    ctrl = backward(tensor=O, order=2, crossings=True)

    def f(a_ref: Tensor, b_ref: Tensor) -> Tensor:
        return torch.special.xlogy(input=(a_ref + 0.1), other=(b_ref + 0.1)).sum() ** 2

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


### COMPARISON WITH NESTED JACREV

A: Tensor = rand(2, 3, seed=1)
B: Tensor = rand(2, 3, seed=2)
C: Tensor = rand(2, 3, low=-1.7, high=1.7, seed=3)
V: Tensor = rand(3, seed=5)
M: Tensor = rand(2, 3, 3, seed=6)


@pytest.mark.parametrize(
    "function, input",
    [
        (torch.ceil, C),
        (lambda x: (torch.ceil(x) + x) ** 3, C),
    ],
)
def test_CeilXBackward0(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)


@pytest.mark.parametrize(
    "function, input",
    [
        (torch.round, C),
        (lambda x: (torch.round(x) + x) ** 3, C),
    ],
)
def test_RoundXBackward0(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)


@pytest.mark.parametrize(
    "function, input",
    [
        (torch.trunc, C),
        (lambda x: (torch.trunc(x) + x) ** 3, C),
    ],
)
def test_TruncXBackward0(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: torch.round(x, decimals=1), C),
        (lambda x: (torch.round(x, decimals=1) * x).sum(), C),
    ],
)
def test_RoundXBackward1(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: torch.clamp(x, -B, B) ** 3, C),
        (lambda x: torch.clamp(C, x, x + 1) ** 3, B),
        (lambda x: torch.clamp(C, max=x) ** 3, B[0]),
        (lambda x: torch.clamp(x, min=x, max=x) ** 3, C),
        (lambda x: torch.clamp(C, B, x) ** 3, A),
    ],
)
def test_ClampXBackward0(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)


def test_ClampXBackward0_crossed() -> None:
    check_cross_derivatives(lambda x, y, z: torch.clamp(x, y, z) ** 2, [C, A - 1, V])


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: torch.clamp(x, -1, 1) ** 3, C),
        (lambda x: torch.clip(x, min=0.2) ** 3, C),
        (lambda x: torch.clamp(x, max=0.2) ** 3, C),
        (
            lambda x: torch.clamp(x, 0, 1) ** 3,
            torch.tensor([-1.0, 0.0, 0.5, 1.0, 2.0], device=device).double(),
        ),
    ],
)
def test_ClampXBackward1(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)


def test_FmodXBackward0() -> None:
    check_derivatives(lambda x: torch.fmod(x, 0.3) ** 3, C)


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: torch.fmod(x, B) ** 3, C),
        (lambda x: torch.fmod(C, x) ** 3, B),
        (lambda x: torch.fmod(C, x) ** 3, V),
    ],
)
def test_FmodXBackward1(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)


def test_FmodXBackward1_crossed() -> None:
    check_cross_derivatives(lambda x, y: torch.fmod(x, y) ** 2, [C, V])


def test_RemainderXBackward0() -> None:
    check_derivatives(lambda x: torch.remainder(x, 0.3) ** 3, C)


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: torch.remainder(x, B) ** 3, C),
        (lambda x: torch.remainder(C, x) ** 3, B),
        (lambda x: torch.remainder(C, x) ** 3, V),
    ],
)
def test_RemainderXBackward1(
    function: Callable[[Tensor], Tensor], input: Tensor
) -> None:
    check_derivatives(function, input)


def test_RemainderXBackward1_crossed() -> None:
    check_cross_derivatives(lambda x, y: torch.remainder(x, y) ** 2, [C, V])


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: torch.hypot(x, B), C),
        (lambda x: torch.hypot(B, x), C),
        (lambda x: torch.hypot(x, 2 * x**2), C),
        (lambda x: torch.hypot(x, B), V),
    ],
)
def test_HypotXBackward0(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input, order=3)


def test_HypotXBackward0_crossed() -> None:
    check_cross_derivatives(torch.hypot, [C, V])


@pytest.mark.parametrize(
    "function, input",
    [
        (torch.log1p, C / 2),
        (lambda x: torch.log1p(x).prod(), V),
    ],
)
def test_Log1PXBackward0(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input, order=4)


@pytest.mark.parametrize(
    "function, input",
    [
        (torch.logit, A),
        (lambda x: torch.logit(x, eps=0.3), A),
        (lambda x: torch.logit(x).prod(), V),
    ],
)
def test_LogitXBackward0(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input, order=4)


def test_LogitXBackward0_domain() -> None:
    X: Tensor = torch.tensor([-0.5, 0.5, 1.5], device=device, requires_grad=True)
    backward(tensor=torch.logit(X), order=1)
    (gradient,) = torch.autograd.grad(torch.logit(X).sum(), X)
    assert torch.allclose(X.hgrad[0].diagonal(0, 0, 1), gradient, equal_nan=True)


@pytest.mark.parametrize(
    "function, input",
    [
        (torch.median, C),
        (lambda x: torch.median(x) ** 3, C),
        (torch.median, torch.ones_like(C)),
    ],
)
def test_MedianXBackward0(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: torch.median(x, dim=1)[0] ** 3, C),
        (lambda x: torch.median(x, dim=0, keepdim=True)[0] ** 3, C),
        (lambda x: x * torch.median(x, dim=-1, keepdim=True)[0], C),
    ],
)
def test_MedianXBackward1(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)


@pytest.mark.parametrize(
    "function, input",
    [
        (torch.norm, C),
        (lambda x: torch.norm(x, p=1), C),
        (lambda x: torch.norm(x, p=3, dim=1), C),
        (lambda x: torch.norm(x, p=2.5, dim=0, keepdim=True), C),
        (lambda x: torch.norm(x, p=float("inf"), dim=1) ** 2, C),
        (lambda x: torch.norm(x, p=-float("inf")) ** 2, C),
        (lambda x: torch.norm(x, p=-1, dim=1), C),
        (lambda x: torch.linalg.vector_norm(x, ord=4, dim=(0, 2)), M[:, :2, :2]),
        (lambda x: torch.linalg.norm(x), C),
        (lambda x: x / torch.norm(x, dim=1, keepdim=True), C),
        (torch.norm, C[0, :1]),
    ],
)
def test_LinalgVectorNormXBackward0(
    function: Callable[[Tensor], Tensor], input: Tensor
) -> None:
    check_derivatives(function, input)


@pytest.mark.parametrize("exponent", [1.0, 2.0, 3.0, float("inf")])
def test_LinalgVectorNormXBackward0_zeros(exponent: float) -> None:
    X: Tensor = torch.tensor([[0.0, 0.0], [0.0, 2.0]], device=device).requires_grad_()
    O: Tensor = torch.norm(X, p=exponent, dim=1)
    backward(tensor=O, order=3)
    (gradient,) = torch.autograd.grad(O.sum(), X)
    assert torch.allclose(X.hgrad[0].sum(dim=0), gradient)
    assert all(bool(derivative.isfinite().all()) for derivative in X.hgrad)


@pytest.mark.parametrize(
    "function, input",
    [
        (torch.std, C),
        (lambda x: torch.std(x, dim=1), C),
        (lambda x: torch.std(x, dim=-1, keepdim=True), C),
        (lambda x: torch.std(x, dim=(0, 2), correction=0), M[:, :2, :2]),
        (lambda x: x / torch.std(x, dim=1, keepdim=True), C),
    ],
)
def test_StdXBackward0(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)


def test_StdXBackward0_constant() -> None:
    X: Tensor = torch.ones(size=(2, 3), device=device, requires_grad=True)
    backward(tensor=torch.std(X, dim=1), order=3)
    assert all(not bool(derivative.any()) for derivative in X.hgrad)


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: torch.std_mean(x, dim=1)[0], C),
        (lambda x: torch.std_mean(x, dim=1)[1] ** 2, C),
        (lambda x: torch.mul(*torch.std_mean(x, dim=0)), C),
        (lambda x: torch.div(*torch.std_mean(x)), A),
    ],
)
def test_StdMeanXBackward0(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)


@pytest.mark.parametrize(
    "function, input",
    [
        (torch.cov, C),
        (lambda x: torch.cov(x, correction=0), C),
    ],
)
def test_cov(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)
