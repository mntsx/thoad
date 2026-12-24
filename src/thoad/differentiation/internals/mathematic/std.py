# Standard Library Dependencies
import math
from typing import Any, Tuple, Union

# PyTorch dependencies
import torch
from torch import Tensor

# Internal dependencies
from thoad.differentiation.internals.base import ReductionFunction
from thoad.differentiation.internals.utils.denull import denull_tensor
from thoad.differentiation.internals.utils.derivate import reduced_std_derivate
from thoad.differentiation.internals.utils.recalibration import recalibrate_dim
from thoad.typing import Shape


class StdXBackward0(ReductionFunction):

    schwarz: bool = True

    def _extract_context(self) -> None:
        # extract info
        saved_correction: Union[None, float] = getattr(
            self._grad_fn, "_saved_correction"
        )
        saved_dim: Union[None, Tuple[int, ...]] = getattr(self._grad_fn, "_saved_dim")
        saved_keepdim: bool = getattr(self._grad_fn, "_saved_keepdim")
        saved_result: Tensor = getattr(self._grad_fn, "_saved_result")
        saved_self: Tensor = getattr(self._grad_fn, "_saved_self")
        # ensure proper tensor configuration
        if saved_result is not None:
            saved_result = saved_result.to(dtype=self._dtype, device=self._device)
            getattr(saved_result, "_fix_weakref")()
        if saved_self is not None:
            saved_self = saved_self.to(dtype=self._dtype, device=self._device)
            getattr(saved_self, "_fix_weakref")()
        # save context
        context: dict[str, Any] = dict()
        context["saved_correction"] = saved_correction
        context["saved_dim"] = saved_dim
        context["saved_keepdim"] = saved_keepdim
        context["saved_result"] = saved_result
        context["saved_self"] = saved_self
        self._context = context
        # process context
        self._process_context()
        return None

    def _process_context(self) -> None:
        # checks
        assert self._context is not None
        # load context
        saved_correction: Union[None, float] = self._context["saved_correction"]
        saved_dim: Union[None, Tuple[int, ...]] = self._context["saved_dim"]
        saved_keepdim: bool = self._context["saved_keepdim"]
        saved_result: Tensor = self._context["saved_result"]
        saved_self: Tensor = self._context["saved_self"]
        # process context
        output: Tensor = denull_tensor(
            tensor=saved_result, dtype=self._dtype, device=self._device
        )
        input: Tensor = denull_tensor(
            tensor=saved_self, dtype=self._dtype, device=self._device
        )
        input_shape: Shape = tuple(input.shape)
        dims: Tuple[int, ...] = tuple(range(input.ndim))
        if saved_dim is not None and len(saved_dim) > 0:
            dims = tuple(recalibrate_dim(dim=d, shape=input_shape) for d in saved_dim)
        correction: float = 1.0 if saved_correction is None else float(saved_correction)
        count: int = math.prod(input_shape[d] for d in dims)
        divisor: float = max(0.0, count - correction)
        # save processed context
        processed_context: dict[str, Any] = dict()
        processed_context["output"] = output
        processed_context["input"] = input
        processed_context["keepdim"] = saved_keepdim
        processed_context["input_shape"] = input_shape
        processed_context["dims"] = dims
        processed_context["divisor"] = divisor
        self._processed_context = processed_context

        return None

    def _compute_derivative(self, out_id: int, order: int) -> Union[None, Tensor]:
        assert self._processed_context is not None
        ### Read context
        divisor: float = self._processed_context["divisor"]
        input: Tensor = self._processed_context["input"]
        output: Tensor = self._processed_context["output"]

        ### Instantiate derivative
        derivative: Union[None, Tensor] = reduced_std_derivate(
            tensor=self._flatten_rows(tensor=input),
            std=output.flatten(),
            divisor=divisor,
            order=order,
        )

        return derivative


class StdMeanXBackward0(ReductionFunction):

    schwarz: bool = True
    _nout: int = 2

    def _extract_context(self) -> None:
        # extract info
        saved_correction: Union[None, float] = getattr(
            self._grad_fn, "_saved_correction"
        )
        saved_dim: Union[None, Tuple[int, ...]] = getattr(self._grad_fn, "_saved_dim")
        saved_keepdim: bool = getattr(self._grad_fn, "_saved_keepdim")
        saved_result0: Tensor = getattr(self._grad_fn, "_saved_result0")
        saved_self: Tensor = getattr(self._grad_fn, "_saved_self")
        # ensure proper tensor configuration
        if saved_result0 is not None:
            saved_result0 = saved_result0.to(dtype=self._dtype, device=self._device)
            getattr(saved_result0, "_fix_weakref")()
        if saved_self is not None:
            saved_self = saved_self.to(dtype=self._dtype, device=self._device)
            getattr(saved_self, "_fix_weakref")()
        # save context
        context: dict[str, Any] = dict()
        context["saved_correction"] = saved_correction
        context["saved_dim"] = saved_dim
        context["saved_keepdim"] = saved_keepdim
        context["saved_result0"] = saved_result0
        context["saved_self"] = saved_self
        self._context = context
        # process context
        self._process_context()
        return None

    def _process_context(self) -> None:
        # checks
        assert self._context is not None
        # load context
        saved_correction: Union[None, float] = self._context["saved_correction"]
        saved_dim: Union[None, Tuple[int, ...]] = self._context["saved_dim"]
        saved_keepdim: bool = self._context["saved_keepdim"]
        saved_result0: Tensor = self._context["saved_result0"]
        saved_self: Tensor = self._context["saved_self"]
        # process context
        output: Tensor = denull_tensor(
            tensor=saved_result0, dtype=self._dtype, device=self._device
        )
        input: Tensor = denull_tensor(
            tensor=saved_self, dtype=self._dtype, device=self._device
        )
        input_shape: Shape = tuple(input.shape)
        dims: Tuple[int, ...] = tuple(range(input.ndim))
        if saved_dim is not None and len(saved_dim) > 0:
            dims = tuple(recalibrate_dim(dim=d, shape=input_shape) for d in saved_dim)
        correction: float = 1.0 if saved_correction is None else float(saved_correction)
        count: int = math.prod(input_shape[d] for d in dims)
        divisor: float = max(0.0, count - correction)
        # save processed context
        processed_context: dict[str, Any] = dict()
        processed_context["output"] = output
        processed_context["input"] = input
        processed_context["keepdim"] = saved_keepdim
        processed_context["input_shape"] = input_shape
        processed_context["dims"] = dims
        processed_context["divisor"] = divisor
        self._processed_context = processed_context

        return None

    def _compute_derivative(self, out_id: int, order: int) -> Union[None, Tensor]:
        assert self._processed_context is not None
        ### Read context
        divisor: float = self._processed_context["divisor"]
        input: Tensor = self._processed_context["input"]
        output: Tensor = self._processed_context["output"]

        ### Instantiate derivative
        rows: Tensor = self._flatten_rows(tensor=input)
        derivative: Union[None, Tensor] = None
        match out_id:
            case 0:
                derivative = reduced_std_derivate(
                    tensor=rows, std=output.flatten(), divisor=divisor, order=order
                )
            case 1 if order == 1:
                derivative = torch.full_like(rows, fill_value=(1 / rows.shape[1]))

        return derivative
