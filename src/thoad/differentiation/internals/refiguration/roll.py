# Standard Library Dependencies
from typing import Any, Tuple

# PyTorch dependencies
from torch import Tensor

# Internal dependencies
from thoad.differentiation.internals.base import LinearFunction
from thoad.differentiation.internals.utils.recalibration import (
    decode_signed,
    recalibrate_dim,
)


class RollXBackward0(LinearFunction):

    schwarz: bool = True

    def _extract_context(self) -> None:
        # extract info
        saved_dims: Tuple[int, ...] = getattr(self._grad_fn, "_saved_dims")
        saved_shifts: Tuple[int, ...] = getattr(self._grad_fn, "_saved_shifts")
        # ensure proper tensor configuration
        # ...
        # save context
        context: dict[str, Any] = dict()
        context["saved_dims"] = saved_dims
        context["saved_shifts"] = saved_shifts
        self._context = context
        # process context
        self._process_context()
        return None

    def _process_context(self) -> None:
        # checks
        assert self._context is not None
        # load context
        saved_dims: Tuple[int, ...] = self._context["saved_dims"]
        saved_shifts: Tuple[int, ...] = self._context["saved_shifts"]
        # process context
        shifts: Tuple[int, ...] = tuple(decode_signed(value=s) for s in saved_shifts)
        # save processed context
        processed_context: dict[str, Any] = dict()
        processed_context["dims"] = saved_dims
        processed_context["shifts"] = shifts
        self._processed_context = processed_context

        return None

    def _mixed_dims(self) -> Tuple[int, ...]:
        assert self._processed_context is not None
        dims: Tuple[int, ...] = self._processed_context["dims"]
        # the whole tensor is flattened if no dimension is specified
        if len(dims) == 0:
            return tuple(range(len(self._shape0)))
        return tuple(recalibrate_dim(dim=d, shape=self._shape0) for d in dims)

    def _pullback(self, derivative: Tensor) -> Tensor:
        assert self._processed_context is not None
        dims: Tuple[int, ...] = self._processed_context["dims"]
        shifts: Tuple[int, ...] = self._processed_context["shifts"]
        inverted_shifts: Tuple[int, ...] = tuple(-s for s in shifts)
        if len(dims) == 0:
            flat_derivative: Tensor = derivative.flatten(start_dim=1)
            flat_derivative = flat_derivative.roll(shifts=inverted_shifts, dims=(1,))
            return flat_derivative.view_as(derivative)
        axes: Tuple[int, ...] = tuple(1 + d for d in self._mixed_dims())
        return derivative.roll(shifts=inverted_shifts, dims=axes)
