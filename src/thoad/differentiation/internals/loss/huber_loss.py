# Standard Library Dependencies
from typing import Any

# PyTorch dependencies
from torch import Tensor

# Internal dependencies
from thoad.differentiation.internals.loss.smooth_l1_loss import SmoothL1LossXBackward0


class HuberLossXBackward0(SmoothL1LossXBackward0):

    def _extract_context(self) -> None:
        # extract info
        saved_reduction: int = getattr(self._grad_fn, "_saved_reduction")
        saved_delta: float = getattr(self._grad_fn, "_saved_delta")
        saved_self: Tensor = getattr(self._grad_fn, "_saved_self")
        saved_target: Tensor = getattr(self._grad_fn, "_saved_target")
        # ensure proper tensor configuration
        saved_self = saved_self.to(dtype=self._dtype, device=self._device)
        getattr(saved_self, "_fix_weakref")()
        saved_target = saved_target.to(dtype=self._dtype, device=self._device)
        getattr(saved_target, "_fix_weakref")()
        # save context
        context: dict[str, Any] = dict()
        context["saved_reduction"] = saved_reduction
        context["saved_beta"] = saved_delta
        context["saved_self"] = saved_self
        context["saved_target"] = saved_target
        self._context = context
        # process context
        self._process_context()
        return None

    def _process_context(self) -> None:
        # huber_loss(delta) is equivalent to delta * smooth_l1_loss(beta=delta)
        super()._process_context()
        assert self._context is not None
        assert self._processed_context is not None
        saved_delta: float = self._context["saved_beta"]
        self._processed_context["constant1"] *= saved_delta
        self._processed_context["constant2"] *= saved_delta

        return None
