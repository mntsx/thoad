# Standard Library Dependencies
from typing import Any, Tuple

# PyTorch dependencies
from torch import Tensor

# Internal dependencies
from thoad.differentiation.internals.base import LinearFunction
from thoad.differentiation.internals.utils.recalibration import recalibrate_dim


class FlipXBackward0(LinearFunction):

    schwarz: bool = True

    def _extract_context(self) -> None:
        # extract info
        saved_dims: Tuple[int, ...] = getattr(self._grad_fn, "_saved_dims")
        # ensure proper tensor configuration
        # ...
        # save context
        context: dict[str, Any] = dict()
        context["saved_dims"] = saved_dims
        self._context = context
        # process context
        self._process_context()
        return None

    def _process_context(self) -> None:
        # checks
        assert self._context is not None
        # load context
        saved_dims: Tuple[int, ...] = self._context["saved_dims"]
        # process context
        # ...
        # save processed context
        processed_context: dict[str, Any] = dict()
        processed_context["dims"] = saved_dims
        self._processed_context = processed_context

        return None

    def _mixed_dims(self) -> Tuple[int, ...]:
        assert self._processed_context is not None
        dims: Tuple[int, ...] = self._processed_context["dims"]
        return tuple(recalibrate_dim(dim=d, shape=self._shape0) for d in dims)

    def _pullback(self, derivative: Tensor) -> Tensor:
        assert self._processed_context is not None
        return derivative.flip(dims=tuple(1 + d for d in self._mixed_dims()))
