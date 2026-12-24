# Standard Library Dependencies
from typing import Any, Tuple, Union

# PyTorch dependencies
from torch import Tensor

# Internal dependencies
from thoad.differentiation.internals.base import ReductionFunction
from thoad.differentiation.internals.utils.denull import denull_tensor
from thoad.differentiation.internals.utils.derivate import reduced_norm_derivate
from thoad.differentiation.internals.utils.recalibration import recalibrate_dim
from thoad.typing import Shape


class LinalgVectorNormXBackward0(ReductionFunction):

    schwarz: bool = True

    def _extract_context(self) -> None:
        # extract info
        saved_dim: Union[None, Tuple[int, ...]] = getattr(self._grad_fn, "_saved_dim")
        saved_keepdim: bool = getattr(self._grad_fn, "_saved_keepdim")
        saved_ord: float = getattr(self._grad_fn, "_saved_ord")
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
        context["saved_dim"] = saved_dim
        context["saved_keepdim"] = saved_keepdim
        context["saved_ord"] = saved_ord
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
        saved_dim: Union[None, Tuple[int, ...]] = self._context["saved_dim"]
        saved_keepdim: bool = self._context["saved_keepdim"]
        saved_ord: float = self._context["saved_ord"]
        saved_result: Tensor = self._context["saved_result"]
        saved_self: Tensor = self._context["saved_self"]
        # process context
        output: Tensor = denull_tensor(
            tensor=saved_result, dtype=self._dtype, device=self._device
        )
        input: Tensor = denull_tensor(
            tensor=saved_self, dtype=self._dtype, device=self._device
        )
        exponent: float = float(saved_ord)
        input_shape: Shape = tuple(input.shape)
        dims: Tuple[int, ...] = tuple(range(input.ndim))
        if saved_dim is not None and len(saved_dim) > 0:
            dims = tuple(recalibrate_dim(dim=d, shape=input_shape) for d in saved_dim)
        # save processed context
        processed_context: dict[str, Any] = dict()
        processed_context["output"] = output
        processed_context["input"] = input
        processed_context["keepdim"] = saved_keepdim
        processed_context["exponent"] = exponent
        processed_context["input_shape"] = input_shape
        processed_context["dims"] = dims
        self._processed_context = processed_context

        return None

    def _compute_derivative(self, out_id: int, order: int) -> Union[None, Tensor]:
        assert self._processed_context is not None
        ### Read context
        exponent: float = self._processed_context["exponent"]
        input: Tensor = self._processed_context["input"]
        output: Tensor = self._processed_context["output"]

        ### Instantiate derivative
        derivative: Union[None, Tensor] = reduced_norm_derivate(
            tensor=self._flatten_rows(tensor=input),
            norm=output.flatten(),
            exponent=exponent,
            order=order,
        )

        return derivative


class NormXBackward1(ReductionFunction):

    schwarz: bool = True

    def _extract_context(self) -> None:
        # extract info
        saved_dim: Union[None, Tuple[int, ...]] = getattr(self._grad_fn, "_saved_dim")
        saved_keepdim: bool = getattr(self._grad_fn, "_saved_keepdim")
        saved_p: float = getattr(self._grad_fn, "_saved_p")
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
        context["saved_dim"] = saved_dim
        context["saved_keepdim"] = saved_keepdim
        context["saved_p"] = saved_p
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
        saved_dim: Union[None, Tuple[int, ...]] = self._context["saved_dim"]
        saved_keepdim: bool = self._context["saved_keepdim"]
        saved_p: float = self._context["saved_p"]
        saved_result: Tensor = self._context["saved_result"]
        saved_self: Tensor = self._context["saved_self"]
        # process context
        output: Tensor = denull_tensor(
            tensor=saved_result, dtype=self._dtype, device=self._device
        )
        input: Tensor = denull_tensor(
            tensor=saved_self, dtype=self._dtype, device=self._device
        )
        exponent: float = float(saved_p)
        input_shape: Shape = tuple(input.shape)
        dims: Tuple[int, ...] = tuple(range(input.ndim))
        if saved_dim is not None and len(saved_dim) > 0:
            dims = tuple(recalibrate_dim(dim=d, shape=input_shape) for d in saved_dim)
        # save processed context
        processed_context: dict[str, Any] = dict()
        processed_context["output"] = output
        processed_context["input"] = input
        processed_context["keepdim"] = saved_keepdim
        processed_context["exponent"] = exponent
        processed_context["input_shape"] = input_shape
        processed_context["dims"] = dims
        self._processed_context = processed_context

        return None

    def _compute_derivative(self, out_id: int, order: int) -> Union[None, Tensor]:
        assert self._processed_context is not None
        ### Read context
        exponent: float = self._processed_context["exponent"]
        input: Tensor = self._processed_context["input"]
        output: Tensor = self._processed_context["output"]

        ### Instantiate derivative
        derivative: Union[None, Tensor] = reduced_norm_derivate(
            tensor=self._flatten_rows(tensor=input),
            norm=output.flatten(),
            exponent=exponent,
            order=order,
        )

        return derivative
