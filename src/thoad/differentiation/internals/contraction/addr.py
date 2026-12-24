# Standard Library Dependencies
from typing import Any, Tuple

# PyTorch dependencies
from torch import Tensor

# Internal dependencies
from thoad.differentiation.internals.base import AffineProductFunction
from thoad.differentiation.internals.utils.denull import denull_tensor


class AddrXBackward0(AffineProductFunction):

    schwarz: bool = True
    _output_indices: Tuple[int, ...] = (0, 1)
    _factor1_indices: Tuple[int, ...] = (0,)
    _factor2_indices: Tuple[int, ...] = (1,)

    def _extract_context(self) -> None:
        # extract info
        saved_alpha: float = getattr(self._grad_fn, "_saved_alpha")
        saved_beta: float = getattr(self._grad_fn, "_saved_beta")
        saved_vec1: Tensor = getattr(self._grad_fn, "_saved_vec1")
        saved_vec2: Tensor = getattr(self._grad_fn, "_saved_vec2")
        # ensure proper tensor configuration
        if saved_vec1 is not None:
            saved_vec1 = saved_vec1.to(dtype=self._dtype, device=self._device)
            getattr(saved_vec1, "_fix_weakref")()
        if saved_vec2 is not None:
            saved_vec2 = saved_vec2.to(dtype=self._dtype, device=self._device)
            getattr(saved_vec2, "_fix_weakref")()
        # save context
        context: dict[str, Any] = dict()
        context["saved_alpha"] = saved_alpha
        context["saved_beta"] = saved_beta
        context["saved_vec1"] = saved_vec1
        context["saved_vec2"] = saved_vec2
        self._context = context
        # process context
        self._process_context()
        return None

    def _process_context(self) -> None:
        # checks
        assert self._context is not None
        # load context
        saved_alpha: float = self._context["saved_alpha"]
        saved_beta: float = self._context["saved_beta"]
        saved_vec1: Tensor = self._context["saved_vec1"]
        saved_vec2: Tensor = self._context["saved_vec2"]
        # process context
        factor1: Tensor = denull_tensor(
            tensor=saved_vec1, dtype=self._dtype, device=self._device
        )
        factor2: Tensor = denull_tensor(
            tensor=saved_vec2, dtype=self._dtype, device=self._device
        )
        # save processed context
        processed_context: dict[str, Any] = dict()
        processed_context["factor1"] = factor1
        processed_context["factor2"] = factor2
        processed_context["alpha"] = saved_alpha
        processed_context["beta"] = saved_beta
        self._processed_context = processed_context

        return None
