# Standard Library Dependencies
from typing import Any

# PyTorch dependencies
import torch
from torch import Tensor

# Internal dependencies
from thoad.differentiation.internals.mathematic.max import MaxXBackward0, MaxXBackward1
from thoad.differentiation.internals.utils.denull import denull_tensor


class MedianXBackward0(MaxXBackward1):

    def _process_context(self) -> None:
        # checks
        assert self._context is not None
        # load context
        saved_result: Tensor = self._context["saved_result"]
        saved_self: Tensor = self._context["saved_self"]
        # process context
        input: Tensor = denull_tensor(
            tensor=saved_self, dtype=self._dtype, device=self._device
        )
        output: Tensor = denull_tensor(
            tensor=saved_result, dtype=self._dtype, device=self._device
        )
        weight: Tensor = (input == output).to(dtype=self._dtype, device=self._device)
        median_count: int = int(torch.sum(weight).item())
        assert median_count >= 1
        weight /= median_count
        # save processed context
        processed_context: dict[str, Any] = dict()
        processed_context["input"] = input
        processed_context["output"] = output
        processed_context["weight"] = weight
        self._processed_context = processed_context

        return None


class MedianXBackward1(MaxXBackward0):

    pass
