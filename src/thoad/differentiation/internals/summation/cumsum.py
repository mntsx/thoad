# Standard Library Dependencies
from typing import Any, Tuple

# PyTorch dependencies
from torch import Tensor

# Internal dependencies
from thoad.differentiation.internals.base import LinearFunction
from thoad.differentiation.internals.utils.recalibration import recalibrate_dim


class CumsumXBackward0(LinearFunction):

    schwarz: bool = True

    def _extract_context(self) -> None:
        # extract info
        saved_dim: int = getattr(self._grad_fn, "_saved_dim")
        # ensure proper tensor configuration
        # ...
        # save context
        context: dict[str, Any] = dict()
        context["saved_dim"] = saved_dim
        self._context = context
        # process context
        self._process_context()
        return None

    def _process_context(self) -> None:
        # checks
        assert self._context is not None
        # load context
        saved_dim: int = self._context["saved_dim"]
        # process context
        # ...
        # save processed context
        processed_context: dict[str, Any] = dict()
        processed_context["dim"] = saved_dim
        self._processed_context = processed_context

        return None

    def _mixed_dims(self) -> Tuple[int, ...]:
        assert self._processed_context is not None
        dim: int = self._processed_context["dim"]
        return (recalibrate_dim(dim=dim, shape=self._shape0),)

    def _pullback(self, derivative: Tensor) -> Tensor:
        assert self._processed_context is not None
        dim: int = self._processed_context["dim"]
        axis: int = 1 + recalibrate_dim(dim=dim, shape=self._shape0)
        # each input contributes to every output placed at its position or after it
        return derivative.flip(dims=(axis,)).cumsum(dim=axis).flip(dims=(axis,))
