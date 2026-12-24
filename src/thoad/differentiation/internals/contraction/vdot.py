# Standard Library Dependencies
from typing import Any

# PyTorch dependencies
from torch import Tensor

# Internal dependencies
from thoad.differentiation.internals.contraction.dot import DotXBackward0


class VdotXBackward0(DotXBackward0):

    def _extract_context(self) -> None:
        # extract info
        saved_other: Tensor = getattr(self._grad_fn, "_saved_other")
        saved_self: Tensor = getattr(self._grad_fn, "_saved_self")
        # ensure proper tensor configuration
        if saved_other is not None:
            saved_other = saved_other.to(dtype=self._dtype, device=self._device)
            getattr(saved_other, "_fix_weakref")()
        if saved_self is not None:
            saved_self = saved_self.to(dtype=self._dtype, device=self._device)
            getattr(saved_self, "_fix_weakref")()
        # save context
        context: dict[str, Any] = dict()
        context["saved_self"] = saved_self
        context["saved_tensor"] = saved_other
        self._context = context
        # process context
        self._process_context()
        return None
