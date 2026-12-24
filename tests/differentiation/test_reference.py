# Standard Library Dependencies
from typing import Callable

# PyTorch dependencies
import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

# Internal dependencies
import thoad.config as config
from thoad import Controller, backward
from tests.differentiation.utils import (
    check_cross_derivatives,
    check_derivatives,
    device,
    rand,
)

A: Tensor = rand(2, 3, seed=1)
B: Tensor = rand(2, 3, seed=2)
S: Tensor = rand(3, 3, seed=3)
V: Tensor = rand(3, seed=4)
M: Tensor = rand(4, 2, 3, seed=5)
P: Tensor = rand(4, 3, seed=6)


### OPERATORS THAT RECEIVE THE SAME TENSOR MORE THAN ONCE


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: x * x, A),
        (lambda x: x + x, A),
        (lambda x: x - x, A),
        (lambda x: x / x, A),
        (lambda x: x**x, A),
        (lambda x: x @ x, S),
        (lambda x: torch.dot(x, x), V),
        (lambda x: x.sin() * x.sin(), A),
        (lambda x: (lambda y: y * y)(x.exp()), A),
        (lambda x: torch.where(x > 0.5, x, x), A),
        (lambda x: F.scaled_dot_product_attention(x, x, x), A),
    ],
)
def test_repeated_input(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)


def test_repeated_input_hook() -> None:
    X: Tensor = A.clone().requires_grad_()
    Y: Tensor = X.sin()
    ctrl: Controller = Controller(tensor=(Y * Y))
    ctrl.register_backward_hook(
        variables=[Y],
        hook=lambda grad_data, context: (2 * grad_data[0], *grad_data[1:]),
    )
    ctrl.backward(order=1)
    reference: Tensor = 2 * torch.func.jacrev(lambda x: x.sin() ** 2)(A)
    assert torch.allclose(X.hgrad[0].flatten(), reference.flatten())


### JOINT OF PATHS WITH DIFFERENT INDEPENDENT DIMENSIONS


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: x + x.T, S),
        (lambda x: x + x.t(), S),
        (lambda x: (x + x.T) ** 2, S),
        (lambda x: x * x.t(), S),
        (lambda x: x @ x.t(), A),
        (lambda x: x @ x.T @ x, A),
        (lambda x: (x @ x.T @ x + x) ** 2, S),
        (lambda x: (x @ x.T @ x + x) ** 2, A),
        (lambda x: x.flatten().unsqueeze(0) * x.sum(), A),
        (lambda x: x.sin() + x.sum(1, keepdim=True), A),
        (lambda x: torch.tanh(P @ x) + (P @ x.sin()) * x.sum(0), S),
        (lambda x: x.softmax(1) * x.permute(1, 0), S),
        (lambda x: (x.view(9) ** 2).view(3, 3) @ x.T, S),
        (lambda x: x - x.mean(1, keepdim=True) + x.T.exp(), S),
    ],
)
def test_joined_paths(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)


### BROADCASTING AGAINST CONSTANTS


@pytest.mark.parametrize(
    "function, input",
    [
        (lambda x: x.view(3, 1) * V, V),
        (lambda x: x.unsqueeze(1) * V, V),
        (lambda x: x.unsqueeze(0) + S, V),
        (lambda x: x.sin().unsqueeze(1) / V, V),
        (lambda x: x * S, V),
        (lambda x: x.exp() * M, V),
        (lambda x: x.exp() * M, A[:, :1]),
        (lambda x: x.mean(1).unsqueeze(1) * A, A),
        (lambda x: x - x.mean(1).unsqueeze(1), A),
        (lambda x: (x.exp() * S).sin() + x.cos() * S, V),
        (lambda x: x.sum() * S, S),
        (lambda x: S - x.view(3, 1), V),
        (lambda x: torch.maximum(x.view(3, 1), S), V),
        (lambda x: (x.view(1, 3) * S) @ (x * S.T), V),
    ],
)
def test_broadcasting(function: Callable[[Tensor], Tensor], input: Tensor) -> None:
    check_derivatives(function, input)


@pytest.mark.parametrize(
    "function",
    [
        lambda a, v: a * v,
        lambda a, v: a / v,
        lambda a, v: a**v,
        lambda a, v: a - v.exp(),
        lambda a, v: a.view(1, 2, 3) * v,
        lambda a, v: a * (v * M),
        lambda a, v: torch.maximum(a, v),
        lambda a, v: torch.tanh(a @ S + v) * v,
    ],
)
def test_broadcasting_crossings(function: Callable[..., Tensor]) -> None:
    check_cross_derivatives(function, [A, V])


### NETWORKS


def _network_inputs() -> list[Tensor]:
    return [rand(4, 3, seed=7), rand(3, 2, seed=8), rand(2, 4, seed=9)]


def test_two_layers_default_options() -> None:
    X: Tensor
    W1: Tensor
    W2: Tensor
    X, W1, W2 = _network_inputs()
    check_derivatives(lambda w: torch.tanh(X @ w) @ W2, W1)
    check_derivatives(lambda w: torch.tanh(X @ W1) @ w, W2)
    # both weights at once
    W1.requires_grad_()
    W2.requires_grad_()
    T: Tensor = torch.tanh(X @ W1) @ W2
    backward(tensor=T, order=2)
    H: Tensor = torch.func.hessian(lambda w: torch.tanh(X @ w) @ W2.detach())(
        W1.detach()
    )
    assert torch.allclose(W1.hgrad[1].flatten(), H.flatten())
    assert torch.count_nonzero(W2.hgrad[1]) == 0
    assert W2.hgrad[1].shape == (T.numel(), *W2.shape, *W2.shape)


def test_groups() -> None:
    X: Tensor = rand(4, 3, seed=7)
    Ws: list[Tensor] = [rand(3, 2, seed=8), rand(2, 3, seed=9), rand(3, 2, seed=10)]

    def f(w1: Tensor, w2: Tensor, w3: Tensor) -> Tensor:
        return torch.tanh(torch.tanh(X @ w1) @ w2) @ w3

    references: tuple = torch.func.hessian(f, argnums=(0, 1, 2))(*Ws)
    for W in Ws:
        W.requires_grad_()
    ctrl: Controller = backward(
        tensor=f(*Ws), order=2, groups=[[Ws[0], Ws[1]], [Ws[2]]]
    )
    for i, j in ((0, 0), (0, 1), (1, 0), (1, 1), (2, 2)):
        D: Tensor = ctrl.fetch_hgrad([Ws[i], Ws[j]])[0]
        assert torch.allclose(D.flatten(), references[i][j].flatten())
    with pytest.raises(KeyError):
        ctrl.fetch_hgrad([Ws[0], Ws[2]])


def test_crossings() -> None:
    X, W1, W2 = _network_inputs()
    check_cross_derivatives(lambda w1, w2: torch.tanh(X @ w1) @ w2, [W1, W2])
    check_cross_derivatives(lambda w1, w2: (X @ w1 @ w2).softmax(1), [W1, W2])


### GRADIENT


@pytest.mark.parametrize("batch", (True, False))
@pytest.mark.parametrize("input", (V, A, M))
def test_gradient(monkeypatch: pytest.MonkeyPatch, batch: bool, input: Tensor) -> None:
    monkeypatch.setattr(config, "BATCH_OPTIMIZATION", batch)
    G: Tensor = rand(*input.shape, seed=11)
    X: Tensor = input.clone().requires_grad_()
    backward(tensor=torch.sin(X), order=2, gradient=G)
    f: Callable[[Tensor], Tensor] = lambda x: (G * torch.sin(x)).sum()
    assert X.hgrad[0].shape == (1, *X.shape)
    assert torch.allclose(X.hgrad[0].flatten(), torch.func.grad(f)(input).flatten())
    assert torch.allclose(X.hgrad[1].flatten(), torch.func.hessian(f)(input).flatten())


### DERIVATIVES OF INTERMEDIATE TENSORS & METADATA


def test_null_derivative_of_intermediate_tensor() -> None:
    X, W1, W2 = _network_inputs()
    H: Tensor = torch.tanh(X @ W1.requires_grad_())
    T: Tensor = H @ W2.requires_grad_()
    ctrl: Controller = Controller(tensor=T)
    ctrl.require_grad_([H, H])
    ctrl.backward(order=2, crossings=True)
    D: Tensor
    D, (shapes, indeps, vperm) = ctrl.fetch_hgrad([H, H])
    assert D.shape == (T.numel(), *H.shape, *H.shape)
    assert torch.count_nonzero(D) == 0
    assert shapes == (tuple(H.shape), tuple(H.shape))
    assert len(indeps) == 2


def test_metadata_order() -> None:
    for _ in range(20):
        X, W1, W2 = _network_inputs()
        W1.requires_grad_()
        W2.requires_grad_()
        T: Tensor = torch.tanh(X @ W1) @ W2
        ctrl: Controller = backward(tensor=T, order=2, crossings=True)
        for key in ([W1, W2], [W2, W1], [W1, W1]):
            expected: tuple = tuple(tuple(W.shape) for W in key)
            for keep_batch in (True, False):
                _, (shapes, _, _) = ctrl.fetch_hgrad(key, keep_batch=keep_batch)
                assert shapes == expected


def test_keep_schwarz_permutation() -> None:
    X, W1, W2 = _network_inputs()
    W1.requires_grad_()
    W2.requires_grad_()
    T: Tensor = torch.tanh(X @ W1) @ W2
    ctrl: Controller = backward(tensor=T, order=2, crossings=True)
    for key in ([W1, W2], [W2, W1]):
        D: Tensor = ctrl.fetch_hgrad(key)[0]
        K, (shapes, _, vperm) = ctrl.fetch_hgrad(key, keep_schwarz=True)
        # apply the permutation of the variables on the blocks of dimensions
        blocks: list[list[int]] = [[1, 2], [3, 4]]
        assert torch.equal(K.permute(0, *(d for v in vperm for d in blocks[v])), D)


def test_deep_graph() -> None:
    X: Tensor = torch.full((1,), 0.5, dtype=torch.float64, device=device)
    X.requires_grad_()
    Y: Tensor = X
    for _ in range(320):
        Y = Y + 1
    for _ in range(160):
        Y = Y * 1.0
    backward(tensor=Y, order=1)
    assert X.hgrad[0].item() == 1.0


@pytest.mark.parametrize("operator", [torch.mul, torch.div, torch.pow, torch.maximum])
def test_broadcasting_less_dimensions(operator: Callable) -> None:
    # the operator receives tensors with less dimensions than the independent ones
    check_cross_derivatives(lambda x, y: x * operator(x[0], y), [A, V])
    check_cross_derivatives(lambda x, y: M * operator(y, x[:1, :1]), [A, V])
