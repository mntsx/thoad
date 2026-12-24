# Standard Library Dependencies
from typing import Any, Tuple, Union

# PyTorch dependencies
from torch import Tensor

# Internal dependencies
from thoad.differentiation.internals.base import ElementwiseFunction
from thoad.differentiation.internals.utils.denull import denull_tensor


class HardshrinkXBackward0(ElementwiseFunction):

    schwarz: bool = True

    def _extract_context(self) -> None:
        # extract info
        saved_lambd: float = getattr(self._grad_fn, "_saved_lambd")
        saved_self: Tensor = getattr(self._grad_fn, "_saved_self")
        # ensure proper tensor configuration
        if saved_self is not None:
            saved_self = saved_self.to(dtype=self._dtype, device=self._device)
            getattr(saved_self, "_fix_weakref")()
        # save context
        context: dict[str, Any] = dict()
        context["saved_lambd"] = saved_lambd
        context["saved_self"] = saved_self
        self._context = context
        # process context
        self._process_context()
        return None

    def _process_context(self) -> None:
        # checks
        assert self._context is not None
        # load context
        saved_lambd: float = self._context["saved_lambd"]
        saved_self: Tensor = self._context["saved_self"]
        # process context
        input: Tensor = denull_tensor(
            tensor=saved_self, dtype=self._dtype, device=self._device
        )
        weight: Tensor = (abs(input) > saved_lambd).to(dtype=self._dtype)
        # save processed context
        processed_context: dict[str, Any] = dict()
        processed_context["input"] = input
        processed_context["weight"] = weight
        self._processed_context = processed_context

        return None

    def _compute_derivative(self, orders: Tuple[int, ...]) -> Union[None, Tensor]:
        assert self._processed_context is not None
        ### Read context
        weight: Tensor = self._processed_context["weight"]

        ### Instantiate derivative
        derivative: Union[None, Tensor] = None
        if sum(orders) == 1:
            derivative = weight

        return derivative


class SoftshrinkXBackward0(HardshrinkXBackward0):

    pass
