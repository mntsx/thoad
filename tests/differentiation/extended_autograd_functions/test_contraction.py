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

device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


### MATRIX MULTIPLICATION


def test_AddmmXBackward0() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    M1: Tensor
    M2: Tensor
    O: Tensor

    # Shape tests with different grad combinations
    for reqx, reqm1, reqm2 in [
        (True, True, True),
        (True, True, False),
        (True, False, True),
        (False, True, True),
    ]:
        for beta in [1.0, 1.5]:
            X = torch.rand(size=(4, 8), requires_grad=reqx, device=device)
            M1 = torch.rand(size=(4, 6), requires_grad=reqm1, device=device)
            M2 = torch.rand(size=(6, 8), requires_grad=reqm2, device=device)
            O = torch.addmm(input=X, mat1=M1, mat2=M2, beta=beta)
            backward(tensor=O, order=order, crossings=True)
            for i in range(order):
                if reqx:
                    assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))
                if reqm1:
                    assert M1.hgrad[i].shape == (O.numel(), *(M1.shape * (i + 1)))
                if reqm2:
                    assert M2.hgrad[i].shape == (O.numel(), *(M2.shape * (i + 1)))

    # First derivative vs torch.autograd
    for reqx, reqm1, reqm2 in [
        (True, True, True),
        (True, True, False),
        (True, False, True),
        (False, True, True),
    ]:
        for beta in [1.0, 1.5]:
            X = torch.rand(size=(4, 8), requires_grad=reqx, device=device)
            M1 = torch.rand(size=(4, 6), requires_grad=reqm1, device=device)
            M2 = torch.rand(size=(6, 8), requires_grad=reqm2, device=device)
            O = torch.addmm(input=X, mat1=M1, mat2=M2, beta=beta)
            O = O.sum() ** 2
            backward(tensor=O, order=order, crossings=True)
            O.backward()
            if reqx:
                assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)
            if reqm1:
                assert torch.allclose(M1.hgrad[0].flatten(), M1.grad.flatten())
            if reqm2:
                assert torch.allclose(M2.hgrad[0].flatten(), M2.grad.flatten())

    # Second derivatives with cross terms (all grads enabled)
    X = torch.rand(size=(4, 8), requires_grad=True, device=device)
    M1 = torch.rand(size=(4, 6), requires_grad=True, device=device)
    M2 = torch.rand(size=(6, 8), requires_grad=True, device=device)
    O = torch.addmm(input=X, mat1=M1, mat2=M2)
    O = O.sum() ** 2
    ctrl = backward(tensor=O, order=2, crossings=True)

    def f(x_ref: Tensor, m1_ref: Tensor, m2_ref: Tensor) -> Tensor:
        return torch.addmm(x_ref, m1_ref, m2_ref).sum() ** 2

    full_hessian: Tuple[Tuple[Tensor, ...], ...] = torch.autograd.functional.hessian(
        f, (X, M1, M2)
    )
    H00, _ = ctrl.fetch_hgrad([X, X], keep_batch=False)
    H01, _ = ctrl.fetch_hgrad([X, M1], keep_batch=False)
    H02, _ = ctrl.fetch_hgrad([X, M2], keep_batch=False)
    H10, _ = ctrl.fetch_hgrad([M1, X], keep_batch=False)
    H11, _ = ctrl.fetch_hgrad([M1, M1], keep_batch=False)
    H12, _ = ctrl.fetch_hgrad([M1, M2], keep_batch=False)
    H20, _ = ctrl.fetch_hgrad([M2, X], keep_batch=False)
    H21, _ = ctrl.fetch_hgrad([M2, M1], keep_batch=False)
    H22, _ = ctrl.fetch_hgrad([M2, M2], keep_batch=False)
    assert torch.allclose(H00.flatten(), full_hessian[0][0].flatten(), atol=1e-4)
    assert torch.allclose(H01.flatten(), full_hessian[0][1].flatten(), atol=1e-4)
    assert torch.allclose(H02.flatten(), full_hessian[0][2].flatten(), atol=1e-4)
    assert torch.allclose(H10.flatten(), full_hessian[1][0].flatten(), atol=1e-4)
    assert torch.allclose(H11.flatten(), full_hessian[1][1].flatten(), atol=1e-4)
    assert torch.allclose(H12.flatten(), full_hessian[1][2].flatten(), atol=1e-4)
    assert torch.allclose(H20.flatten(), full_hessian[2][0].flatten(), atol=1e-4)
    assert torch.allclose(H21.flatten(), full_hessian[2][1].flatten(), atol=1e-4)
    assert torch.allclose(H22.flatten(), full_hessian[2][2].flatten(), atol=1e-4)


def test_BmmXBackward0() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    Y: Tensor
    O: Tensor

    # Shape tests with grad combinations
    for reqx, reqy in [(True, True), (True, False), (False, True)]:
        X = torch.rand(size=(2, 3, 4), requires_grad=reqx, device=device)
        Y = torch.rand(size=(2, 4, 5), requires_grad=reqy, device=device)
        O = torch.bmm(input=X, mat2=Y)
        backward(tensor=O, order=order, crossings=True)
        for i in range(order):
            if reqx:
                assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))
            if reqy:
                assert Y.hgrad[i].shape == (O.numel(), *(Y.shape * (i + 1)))

    # First derivative vs torch.autograd
    for reqx, reqy in [(True, True), (True, False), (False, True)]:
        X = torch.rand(size=(2, 3, 4), requires_grad=reqx, device=device)
        Y = torch.rand(size=(2, 4, 5), requires_grad=reqy, device=device)
        O = torch.bmm(input=X, mat2=Y)
        O = O.sum() ** 2
        backward(tensor=O, order=order, crossings=True)
        O.backward()
        if reqx:
            assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)
        if reqy:
            assert torch.allclose(Y.hgrad[0].flatten(), Y.grad.flatten(), atol=1e-4)

    # Second derivatives with cross terms
    X = torch.rand(size=(2, 3, 4), requires_grad=True, device=device)
    Y = torch.rand(size=(2, 4, 5), requires_grad=True, device=device)
    O = torch.bmm(input=X, mat2=Y)
    O = O.sum() ** 2
    ctrl = backward(tensor=O, order=2, crossings=True)

    def f(x_ref: Tensor, y_ref: Tensor) -> Tensor:
        return torch.bmm(x_ref, y_ref).sum() ** 2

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


def test_DotXBackward0() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    Y: Tensor
    O: Tensor

    # Shape tests with grad combinations
    for reqx, reqy in [(True, True), (True, False), (False, True)]:
        X = torch.rand(10, requires_grad=reqx, device=device)
        Y = torch.rand(10, requires_grad=reqy, device=device)
        O = torch.dot(input=X, tensor=Y)
        backward(tensor=O, order=order, crossings=True)
        for i in range(order):
            if reqx:
                assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))
            if reqy:
                assert Y.hgrad[i].shape == (O.numel(), *(Y.shape * (i + 1)))

    # First derivative
    for reqx, reqy in [(True, True), (True, False), (False, True)]:
        X = torch.rand(10, requires_grad=reqx, device=device)
        Y = torch.rand(10, requires_grad=reqy, device=device)
        O = torch.dot(input=X, tensor=Y)
        O = O.sum() ** 2
        backward(tensor=O, order=order, crossings=True)
        O.backward()
        if reqx:
            assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)
        if reqy:
            assert torch.allclose(Y.hgrad[0].flatten(), Y.grad.flatten(), atol=1e-4)

    # Second derivatives
    X = torch.rand(10, requires_grad=True, device=device)
    Y = torch.rand(10, requires_grad=True, device=device)
    O = torch.dot(input=X, tensor=Y) ** 2
    ctrl = backward(tensor=O, order=2, crossings=True)

    def f(a_ref: Tensor, b_ref: Tensor) -> Tensor:
        return torch.dot(a_ref, b_ref) ** 2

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


def test_MmXBackward0() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    Y: Tensor
    O: Tensor

    # Shape tests with grad combinations
    for reqx, reqy in [(True, True), (True, False), (False, True)]:
        X = torch.rand(size=(6, 4), requires_grad=reqx, device=device)
        Y = torch.rand(size=(4, 5), requires_grad=reqy, device=device)
        O = torch.mm(input=X, mat2=Y)
        backward(tensor=O, order=order, crossings=True)
        for i in range(order):
            if reqx:
                assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))
            if reqy:
                assert Y.hgrad[i].shape == (O.numel(), *(Y.shape * (i + 1)))

    # First derivative
    for reqx, reqy in [(True, True), (True, False), (False, True)]:
        X = torch.rand(size=(6, 4), requires_grad=reqx, device=device)
        Y = torch.rand(size=(4, 5), requires_grad=reqy, device=device)
        O = torch.mm(input=X, mat2=Y)
        O = O.sum() ** 2
        backward(tensor=O, order=1)
        O.backward()
        if reqx:
            assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)
        if reqy:
            assert torch.allclose(Y.hgrad[0].flatten(), Y.grad.flatten(), atol=1e-4)

    # Second derivatives with cross terms
    X = torch.rand(size=(6, 4), requires_grad=True, device=device)
    Y = torch.rand(size=(4, 5), requires_grad=True, device=device)
    O = torch.mm(input=X, mat2=Y)
    O = O.sum() ** 2
    ctrl = backward(tensor=O, order=2, crossings=True)

    def f(a_ref: Tensor, b_ref: Tensor) -> Tensor:
        return torch.mm(a_ref, b_ref).sum() ** 2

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


def test_MvXBackward0() -> None:
    ctrl: Controller
    order: int = 2
    X: Tensor
    Y: Tensor
    O: Tensor

    # Shape tests with grad combinations
    for reqx, reqy in [(True, True), (True, False), (False, True)]:
        X = torch.rand(size=(6, 4), requires_grad=reqx, device=device)
        Y = torch.rand(size=(4,), requires_grad=reqy, device=device)
        O = torch.mv(input=X, vec=Y)
        backward(tensor=O, order=order, crossings=True)
        for i in range(order):
            if reqx:
                assert X.hgrad[i].shape == (O.numel(), *(X.shape * (i + 1)))
            if reqy:
                assert Y.hgrad[i].shape == (O.numel(), *(Y.shape * (i + 1)))

    # First derivative vs torch.autograd
    for reqx, reqy in [(True, True), (True, False), (False, True)]:
        X = torch.rand(size=(6, 4), requires_grad=reqx, device=device)
        Y = torch.rand(size=(4,), requires_grad=reqy, device=device)
        O = torch.mv(input=X, vec=Y)
        O = O.sum() ** 2
        backward(tensor=O, order=1)
        O.backward()
        if reqx:
            assert torch.allclose(X.hgrad[0].flatten(), X.grad.flatten(), atol=1e-4)
        if reqy:
            assert torch.allclose(Y.hgrad[0].flatten(), Y.grad.flatten())

    # Second derivatives including cross terms
    # X = torch.rand(size=(6, 4), requires_grad=True, device=device)
    # Y = torch.rand(size=(4,), requires_grad=True, device=device)
    X = torch.rand(size=(3, 2), requires_grad=True, device=device)
    Y = torch.rand(size=(2,), requires_grad=True, device=device)
    O = torch.mv(input=X, vec=Y)
    O = O.sum() ** 2
    ctrl = backward(tensor=O, order=2, crossings=True)

    def f(a_ref: Tensor, b_ref: Tensor) -> Tensor:
        return torch.mv(input=a_ref, vec=b_ref).sum() ** 2

    full_hessian = torch.autograd.functional.hessian(f, (X, Y))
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
S: Tensor = rand(3, 3, seed=4)
V: Tensor = rand(3, seed=5)
M: Tensor = rand(2, 3, 3, seed=6)


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: torch.addbmm(x, M, M, beta=0.5) ** 2, S),
        (lambda x: torch.addbmm(S, x, M, alpha=2), M),
        (lambda x: torch.addbmm(S, M, x), M),
        (lambda x: torch.addbmm(S, x, x.sin(), beta=2, alpha=3), M),
    ],
)
def test_AddbmmXBackward0(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input, order=2)


def test_AddbmmXBackward0_crossed() -> None:
    check_cross_derivatives(torch.addbmm, [V, M, M])


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: torch.addmv(x, S, V, beta=0.5) ** 3, V),
        (lambda x: torch.addmv(V, x, V, alpha=2) ** 3, S),
        (lambda x: torch.addmv(x, S, x**2), V),
        (lambda x: torch.addmv(x, S, V) ** 3, V[:1]),
    ],
)
def test_AddmvXBackward0(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)


def test_AddmvXBackward0_crossed() -> None:
    check_cross_derivatives(torch.addmv, [V, S, V])


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: torch.addr(x, V, V, beta=0.5) ** 3, S),
        (lambda x: torch.addr(S, x, V, alpha=2) ** 3, V),
        (lambda x: torch.addr(x, x, x), V),
    ],
)
def test_AddrXBackward0(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)


def test_AddrXBackward0_scale() -> None:
    check_cross_derivatives(
        lambda x, y: torch.addr(S, x, y, alpha=2.0, beta=3.0), [V, A[0]]
    )


def test_AddrXBackward0_crossed() -> None:
    check_cross_derivatives(torch.addr, [S, V, V])


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: torch.baddbmm(x, M, M, beta=0.5) ** 2, S),
        (lambda x: torch.baddbmm(M, x, M, alpha=2), M),
        (lambda x: torch.baddbmm(M, M, x), M),
        (lambda x: torch.baddbmm(M, x, x.sin(), beta=2, alpha=3), M),
    ],
)
def test_BaddbmmXBackward0(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input, order=2)


def test_BaddbmmXBackward0_crossed() -> None:
    check_cross_derivatives(torch.baddbmm, [M, M, M])


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: torch.vdot(x, V), A[0]),
        (lambda x: torch.vdot(V, x) ** 3, A[0]),
        (lambda x: torch.vdot(x, x**2), V),
    ],
)
def test_VdotXBackward0(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)


def test_VdotXBackward0_crossed() -> None:
    check_cross_derivatives(torch.vdot, [V, A[0]])


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: torch.inner(x, V) ** 3, A[0]),
        (lambda x: torch.inner(x, B), A),
        (lambda x: torch.inner(x, x), V),
    ],
)
def test_inner(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: torch.linalg.vecdot(x, B) ** 3, A),
        (lambda x: torch.linalg.vecdot(x, x**2, dim=0), A),
    ],
)
def test_vecdot(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: torch.tensordot(x, B.T, dims=1) ** 3, A),
        (lambda x: torch.tensordot(M, x, dims=([2], [0])) ** 2, S),
        (lambda x: torch.tensordot(x, x, dims=2), A),
    ],
)
def test_tensordot(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: torch.einsum("ij,ij->i", x, B), A),
        (lambda x: torch.einsum("bij,bjk->ik", M, x), M),
        (lambda x: torch.einsum("ij,kj->ik", x, x), A),
    ],
)
def test_einsum(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input, order=2)
