# Standard Library Dependencies
from typing import Any, Tuple, Union

# PyTorch dependencies
import torch
from torch import Tensor

# Internal dependencies
from thoad.differentiation.internals.base import ElementwiseFunction
from thoad.differentiation.internals.utils.denull import denull_tensor


class MaskedFillXBackward0(ElementwiseFunction):

    schwarz: bool = True

    def _extract_context(self) -> None:
        # extract info
        saved_mask: Tensor = getattr(self._grad_fn, "_saved_mask")
        # ensure proper tensor configuration
        if saved_mask is not None:
            saved_mask = saved_mask.to(dtype=torch.bool, device=self._device)
            getattr(saved_mask, "_fix_weakref")()
        # save context
        context: dict[str, Any] = dict()
        context["saved_mask"] = saved_mask
        self._context = context
        # process context
        self._process_context()
        return None

    def _process_context(self) -> None:
        # checks
        assert self._context is not None
        # load context
        saved_mask: Tensor = self._context["saved_mask"]
        # process context
        mask: Tensor = denull_tensor(
            tensor=saved_mask, dtype=torch.bool, device=self._device
        )
        # save processed context
        processed_context: dict[str, Any] = dict()
        processed_context["mask"] = mask
        self._processed_context = processed_context

        return None

    def _compute_derivative(self, orders: Tuple[int, ...]) -> Union[None, Tensor]:
        assert self._processed_context is not None
        ### Read context
        mask: Tensor = self._processed_context["mask"]

        ### Instantiate derivative
        derivative: Union[None, Tensor] = None
        if sum(orders) == 1:
            derivative = (~mask).to(dtype=self._dtype)

        return derivative
