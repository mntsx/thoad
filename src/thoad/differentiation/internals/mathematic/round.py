# Standard Library Dependencies
from typing import Any, Tuple, Union

# PyTorch dependencies
import torch
from torch import Tensor

# Internal dependencies
from thoad.differentiation.internals.base import ElementwiseFunction

# Every function of this module is piecewise constant


class CeilXBackward0(ElementwiseFunction):

    schwarz: bool = True

    def _extract_context(self) -> None:
        # extract info
        #   no context info
        # ensure proper tensor configuration
        # ...
        # save context
        context: dict[str, Any] = dict()
        # ...
        self._context = context
        # process context
        self._process_context()
        return None

    def _process_context(self) -> None:
        # checks
        assert self._context is not None
        # load context
        # ...
        # process context
        # ...
        # save processed context
        processed_context: dict[str, Any] = dict()
        # ...
        self._processed_context = processed_context

        return None

    def _compute_derivative(self, orders: Tuple[int, ...]) -> Union[None, Tensor]:
        assert self._processed_context is not None
        ### Instantiate derivative
        # null derivatives of order 1 are explicit
        derivative: Union[None, Tensor] = None
        if sum(orders) == 1:
            derivative = torch.zeros(
                size=self._shape0, dtype=self._dtype, device=self._device
            )

        return derivative


class RoundXBackward0(CeilXBackward0):

    pass


class RoundXBackward1(CeilXBackward0):

    pass


class TruncXBackward0(CeilXBackward0):

    pass
