# Standard Library Dependencies
import math
from typing import Any, Tuple, Union

# PyTorch dependencies
import torch
from torch import Tensor

# Internal dependencies
from thoad.differentiation.internals.base import ElementwiseFunction
from thoad.differentiation.internals.utils.denull import denull_tensor


class LdexpXBackward0(ElementwiseFunction):

    schwarz: bool = True
    _nin: int = 2

    def _extract_context(self) -> None:
        # extract info
        saved_other: Tensor = getattr(self._grad_fn, "_saved_other")
        saved_result: Tensor = getattr(self._grad_fn, "_saved_result")
        # ensure proper tensor configuration
        if saved_other is not None:
            saved_other = saved_other.to(dtype=self._dtype, device=self._device)
            getattr(saved_other, "_fix_weakref")()
        if saved_result is not None:
            saved_result = saved_result.to(dtype=self._dtype, device=self._device)
            getattr(saved_result, "_fix_weakref")()
        # save context
        context: dict[str, Any] = dict()
        context["saved_other"] = saved_other
        context["saved_result"] = saved_result
        self._context = context
        # process context
        self._process_context()
        return None

    def _process_context(self) -> None:
        # checks
        assert self._context is not None
        # load context
        saved_other: Tensor = self._context["saved_other"]
        saved_result: Tensor = self._context["saved_result"]
        # process context
        other: Tensor = denull_tensor(
            tensor=saved_other, dtype=self._dtype, device=self._device
        )
        output: Tensor = denull_tensor(
            tensor=saved_result, dtype=self._dtype, device=self._device
        )
        # save processed context
        processed_context: dict[str, Any] = dict()
        processed_context["other"] = other
        processed_context["output"] = output
        self._processed_context = processed_context

        return None

    def _compute_derivative(self, orders: Tuple[int, ...]) -> Union[None, Tensor]:
        assert self._processed_context is not None
        ### Read context
        other: Tensor = self._processed_context["other"]
        output: Tensor = self._processed_context["output"]

        ### Carry out instrumental operations
        constant: float = math.log(2) ** orders[1]

        ### Instantiate derivative
        derivative: Union[None, Tensor] = None
        match orders[0]:
            case 0:
                derivative = constant * output
            case 1:
                derivative = constant * torch.exp2(other)

        return derivative
