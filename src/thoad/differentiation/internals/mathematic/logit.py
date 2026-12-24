# Standard Library Dependencies
from typing import Any, Tuple, Union

# PyTorch dependencies
import torch
from torch import Tensor

# Internal dependencies
from thoad.differentiation.internals.base import ElementwiseFunction
from thoad.differentiation.internals.utils.denull import denull_tensor
from thoad.differentiation.internals.utils.derivate import logit_derivate


class LogitXBackward0(ElementwiseFunction):

    schwarz: bool = True

    def _extract_context(self) -> None:
        # extract info
        saved_eps: Union[None, float] = getattr(self._grad_fn, "_saved_eps")
        saved_self: Tensor = getattr(self._grad_fn, "_saved_self")
        # ensure proper tensor configuration
        if saved_self is not None:
            saved_self = saved_self.to(dtype=self._dtype, device=self._device)
            getattr(saved_self, "_fix_weakref")()
        # save context
        context: dict[str, Any] = dict()
        context["saved_eps"] = saved_eps
        context["saved_self"] = saved_self
        self._context = context
        # process context
        self._process_context()
        return None

    def _process_context(self) -> None:
        # checks
        assert self._context is not None
        # load context
        saved_eps: Union[None, float] = self._context["saved_eps"]
        saved_self: Tensor = self._context["saved_self"]
        # process context
        input: Tensor = denull_tensor(
            tensor=saved_self, dtype=self._dtype, device=self._device
        )
        # save processed context
        processed_context: dict[str, Any] = dict()
        processed_context["input"] = input
        processed_context["eps"] = saved_eps
        self._processed_context = processed_context

        return None

    def _compute_derivative(self, orders: Tuple[int, ...]) -> Union[None, Tensor]:
        assert self._processed_context is not None
        ### Read context
        eps: Union[None, float] = self._processed_context["eps"]
        input: Tensor = self._processed_context["input"]

        ### Carry out instrumental operations
        order: int = orders[0]

        ### Instantiate derivative
        derivative: Tensor = logit_derivate(tensor=input, order=order)
        if eps is None:
            # the function is not defined out of [0, 1]
            valid: Tensor = (input >= 0) & (input <= 1)
            derivative = torch.where(valid, derivative, torch.nan)
        else:
            # the function is constant out of [eps, 1 - eps]
            active: Tensor = (input >= eps) & (input <= 1 - eps)
            derivative = torch.where(active, derivative, torch.zeros_like(derivative))

        return derivative
