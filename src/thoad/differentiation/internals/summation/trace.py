# Standard Library Dependencies
from typing import Any, Tuple

# PyTorch dependencies
import torch
from torch import Tensor

# Internal dependencies
from thoad.differentiation.internals.base import LinearFunction
from thoad.differentiation.internals.utils.denull import denull_shape
from thoad.typing import Shape


class TraceXBackward0(LinearFunction):

    schwarz: bool = True

    def _extract_context(self) -> None:
        # extract info
        saved_self_sym_sizes: Tuple[int, ...] = getattr(
            self._grad_fn, "_saved_self_sym_sizes"
        )
        # ensure proper tensor configuration
        # ...
        # save context
        context: dict[str, Any] = dict()
        context["saved_self_sym_sizes"] = saved_self_sym_sizes
        self._context = context
        # process context
        self._process_context()
        return None

    def _process_context(self) -> None:
        # checks
        assert self._context is not None
        # load context
        saved_self_sym_sizes: Tuple[int, ...] = self._context["saved_self_sym_sizes"]
        # process context
        input_shape: Shape = denull_shape(shape=saved_self_sym_sizes)
        # save processed context
        processed_context: dict[str, Any] = dict()
        processed_context["input_shape"] = input_shape
        self._processed_context = processed_context

        return None

    def _input_shape(self) -> Shape:
        assert self._processed_context is not None
        input_shape: Shape = self._processed_context["input_shape"]
        return input_shape

    def _mixed_dims(self) -> Tuple[int, ...]:
        assert self._processed_context is not None
        return tuple(range(len(self._shape0)))

    def _pullback(self, derivative: Tensor) -> Tensor:
        assert self._processed_context is not None
        input_shape: Shape = self._processed_context["input_shape"]
        diagonal: Tensor
        diagonal = torch.eye(*input_shape, dtype=self._dtype, device=self._device)
        return derivative.reshape(-1, 1, 1) * diagonal
