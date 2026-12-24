# Standard Library Dependencies
from typing import Any, Tuple, Union

# PyTorch dependencies
from torch import Tensor

# Internal dependencies
from thoad.differentiation.internals.base import ReductionFunction
from thoad.differentiation.internals.utils.denull import denull_tensor
from thoad.differentiation.internals.utils.derivate import logabsdet_derivate
from thoad.typing import Shape


class LinalgSlogdetXBackward0(ReductionFunction):

    schwarz: bool = True
    _nout: int = 2

    def _extract_context(self) -> None:
        # extract info
        saved_A: Tensor = getattr(self._grad_fn, "_saved_A")
        # ensure proper tensor configuration
        if saved_A is not None:
            saved_A = saved_A.to(dtype=self._dtype, device=self._device)
            getattr(saved_A, "_fix_weakref")()
        # save context
        context: dict[str, Any] = dict()
        context["saved_A"] = saved_A
        self._context = context
        # process context
        self._process_context()
        return None

    def _process_context(self) -> None:
        # checks
        assert self._context is not None
        # load context
        saved_A: Tensor = self._context["saved_A"]
        # process context
        input: Tensor = denull_tensor(
            tensor=saved_A, dtype=self._dtype, device=self._device
        )
        input_shape: Shape = tuple(input.shape)
        dims: Tuple[int, ...] = (input.ndim - 2, input.ndim - 1)
        keepdim: bool = False
        # save processed context
        processed_context: dict[str, Any] = dict()
        processed_context["input"] = input
        processed_context["input_shape"] = input_shape
        processed_context["dims"] = dims
        processed_context["keepdim"] = keepdim
        self._processed_context = processed_context

        return None

    def _compute_derivative(self, out_id: int, order: int) -> Union[None, Tensor]:
        assert self._processed_context is not None
        ### Read context
        input: Tensor = self._processed_context["input"]

        ### Carry out instrumental operations
        matrices: Tensor = input.reshape(-1, *input.shape[-2:])

        ### Instantiate derivative
        # the sign of the determinant (first output) is piecewise constant
        derivative: Union[None, Tensor] = None
        if out_id == 1:
            derivative = logabsdet_derivate(tensor=matrices, order=order)

        return derivative
