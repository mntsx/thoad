# Standard Library Dependencies
import itertools
from typing import Callable, Iterator, Sequence, Tuple, Union

# PyTorch dependencies
import pytest
import torch
from torch import Tensor

# Internal dependencies
import thoad.config as config
from thoad import Controller, backward

device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def rand(*shape: int, low: float = 0.1, high: float = 0.9, seed: int = 0) -> Tensor:
    """
    Reproducible double precision tensor with values uniform in [low, high).
    """
    generator: torch.Generator = torch.Generator().manual_seed(seed)
    sample: Tensor = torch.rand(size=shape, generator=generator, dtype=torch.float64)
    return (low + (high - low) * sample).to(device=device)


def reference_derivatives(
    function: Callable[[Tensor], Tensor], input: Tensor, order: int
) -> Iterator[Tensor]:
    """
    Yields the derivatives of `function` obtained by nesting torch.func.jacrev.
    """
    derivative: Callable[[Tensor], Tensor] = function
    for _ in range(order):
        derivative = torch.func.jacrev(derivative)
        yield derivative(input.detach())


def check_derivatives(
    function: Callable[[Tensor], Tensor],
    input: Tensor,
    order: int = 3,
    crossings: bool = False,
    atol: float = 1e-8,
    reference: Union[None, Callable[[Tensor], Tensor]] = None,
) -> None:
    """
    Compares thoad with nested torch.func.jacrev for orders 1, ..., `order`, under
    every combination of the batch and schwarz optimizations. An equivalent `reference`
    function can be provided for those that jacrev can not differentiate.
    """
    references: list[Tensor]
    references = list(reference_derivatives(reference or function, input, order))
    options: Tuple[bool, ...] = (True, False)
    with pytest.MonkeyPatch.context() as patch:
        for batch, schwarz in itertools.product(options, repeat=2):
            patch.setattr(config, "BATCH_OPTIMIZATION", batch)
            patch.setattr(config, "SCHWARZ_OPTIMIZATION", schwarz)
            for max_order in range(1, order + 1):
                X: Tensor = input.detach().clone().requires_grad_()
                O: Tensor = function(X)
                backward(tensor=O, order=max_order, crossings=crossings)
                for i in range(max_order):
                    numel: int = O.numel()
                    assert X.hgrad[i].shape == (numel, *(tuple(X.shape) * (i + 1)))
                    assert torch.allclose(
                        X.hgrad[i].flatten(),
                        references[i].flatten(),
                        atol=atol,
                        equal_nan=False,
                    ), (max_order, i + 1, batch, schwarz)
    return None


def check_cross_derivatives(
    function: Callable[..., Tensor],
    inputs: Sequence[Tensor],
    atol: float = 1e-8,
) -> None:
    """
    Compares every second derivative (crossed ones included) of a function of many
    tensors with nested torch.func.jacrev.
    """
    argnums: Tuple[int, ...] = tuple(range(len(inputs)))
    primals: Tuple[Tensor, ...] = tuple(T.detach() for T in inputs)
    first: Callable = torch.func.jacrev(function, argnums=argnums)
    second: Callable = torch.func.jacrev(first, argnums=argnums)
    references: Tuple[Tuple[Tensor, ...], ...] = second(*primals)
    options: Tuple[bool, ...] = (True, False)
    with pytest.MonkeyPatch.context() as patch:
        for batch, schwarz in itertools.product(options, repeat=2):
            patch.setattr(config, "BATCH_OPTIMIZATION", batch)
            patch.setattr(config, "SCHWARZ_OPTIMIZATION", schwarz)
            Xs: list[Tensor] = [T.clone().requires_grad_() for T in primals]
            O: Tensor = function(*Xs)
            ctrl: Controller = backward(tensor=O, order=2, crossings=True)
            for i, j in itertools.product(argnums, repeat=2):
                derivative: Tensor
                derivative, (shapes, _, _) = ctrl.fetch_hgrad([Xs[i], Xs[j]])
                shape: Tuple[int, ...] = (O.numel(), *Xs[i].shape, *Xs[j].shape)
                assert derivative.shape == shape
                assert torch.allclose(
                    derivative.flatten(), references[i][j].flatten(), atol=atol
                ), (i, j, batch, schwarz)
    return None
