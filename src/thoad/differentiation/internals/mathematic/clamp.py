# Standard Library Dependencies
from typing import Any, Tuple, Union

# PyTorch dependencies
from torch import Tensor

# Internal dependencies
from thoad.differentiation.internals.base import ElementwiseFunction
from thoad.differentiation.internals.utils.denull import denull_tensor
from thoad.differentiation.internals.utils.derivate import clamp_derivate


class ClampXBackward0(ElementwiseFunction):

    schwarz: bool = True
    _nin: int = 3

    def _extract_context(self) -> None:
        # extract info
        saved_max: Tensor = getattr(self._grad_fn, "_saved_max")
        saved_min: Tensor = getattr(self._grad_fn, "_saved_min")
        saved_self: Tensor = getattr(self._grad_fn, "_saved_self")
        # ensure proper tensor configuration
        if saved_max is not None:
            saved_max = saved_max.to(dtype=self._dtype, device=self._device)
            getattr(saved_max, "_fix_weakref")()
        if saved_min is not None:
            saved_min = saved_min.to(dtype=self._dtype, device=self._device)
            getattr(saved_min, "_fix_weakref")()
        if saved_self is not None:
            saved_self = saved_self.to(dtype=self._dtype, device=self._device)
            getattr(saved_self, "_fix_weakref")()
        # save context
        context: dict[str, Any] = dict()
        context["saved_max"] = saved_max
        context["saved_min"] = saved_min
        context["saved_self"] = saved_self
        self._context = context
        # process context
        self._process_context()
        return None

    def _process_context(self) -> None:
        # checks
        assert self._context is not None
        # load context
        saved_max: Tensor = self._context["saved_max"]
        saved_min: Tensor = self._context["saved_min"]
        saved_self: Tensor = self._context["saved_self"]
        # process context
        max: Tensor = denull_tensor(
            tensor=saved_max, dtype=self._dtype, device=self._device
        )
        min: Tensor = denull_tensor(
            tensor=saved_min, dtype=self._dtype, device=self._device
        )
        input: Tensor = denull_tensor(
            tensor=saved_self, dtype=self._dtype, device=self._device
        )
        # save processed context
        processed_context: dict[str, Any] = dict()
        processed_context["max"] = max
        processed_context["min"] = min
        processed_context["input"] = input
        self._processed_context = processed_context

        return None

    def _compute_derivative(self, orders: Tuple[int, ...]) -> Union[None, Tensor]:
        assert self._processed_context is not None
        if sum(orders) != 1:
            return None
        ### Read context
        max: Union[None, Tensor] = self._processed_context["max"]
        min: Union[None, Tensor] = self._processed_context["min"]
        input: Tensor = self._processed_context["input"]

        ### Instantiate derivative
        derivative: Tensor = clamp_derivate(
            tensors=(input, min, max), index=orders.index(1)
        )

        return derivative


class ClampXBackward1(ElementwiseFunction):

    schwarz: bool = True

    def _extract_context(self) -> None:
        # extract info
        saved_max: Union[None, float] = getattr(self._grad_fn, "_saved_max")
        saved_min: Union[None, float] = getattr(self._grad_fn, "_saved_min")
        saved_self: Tensor = getattr(self._grad_fn, "_saved_self")
        # ensure proper tensor configuration
        if saved_self is not None:
            saved_self = saved_self.to(dtype=self._dtype, device=self._device)
            getattr(saved_self, "_fix_weakref")()
        # save context
        context: dict[str, Any] = dict()
        context["saved_max"] = saved_max
        context["saved_min"] = saved_min
        context["saved_self"] = saved_self
        self._context = context
        # process context
        self._process_context()
        return None

    def _process_context(self) -> None:
        # checks
        assert self._context is not None
        # load context
        saved_max: Union[None, float] = self._context["saved_max"]
        saved_min: Union[None, float] = self._context["saved_min"]
        saved_self: Tensor = self._context["saved_self"]
        # process context
        input: Tensor = denull_tensor(
            tensor=saved_self, dtype=self._dtype, device=self._device
        )
        weight: Tensor = clamp_derivate(tensors=(input, saved_min, saved_max), index=0)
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
