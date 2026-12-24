# Standard Library Dependencies
from typing import Any, Tuple

# PyTorch dependencies
import torch
from torch import Tensor

# Internal dependencies
from thoad.differentiation.engine.broadcasting.alignment import shape_align_indep
from thoad.differentiation.internals.base import ContractiveFunction
from thoad.differentiation.internals.utils.denull import denull_tensor
from thoad.typing import Shape, Indep, Notation, IDData


class EluXBackward0(ContractiveFunction):

    schwarz: bool = True

    def check_shape(
        self,
        out_id: int,
        inp_id: int,
        shape: Shape,
        indep: Indep,
        crossed: bool,
    ) -> Tuple[Shape, Indep]:
        assert self._processed_context is not None
        assert out_id == 0
        assert inp_id == 0
        # extract input shape
        input: Tensor = self._processed_context["input"]
        # initialize shape and indep projections
        projected_shape: Shape = tuple(input.shape)
        projected_indep: Indep = indep
        if shape != projected_shape:
            projected_indep = shape_align_indep(
                shape=shape,
                indep=indep,
                expected_shape=projected_shape,
            )
        self._shape0 = projected_shape
        return (projected_shape, projected_indep)

    def _extract_context(self) -> None:
        # extract info
        saved_alpha: float = float(getattr(self._grad_fn, "_saved_alpha"))
        saved_input_scale: float
        saved_input_scale = float(getattr(self._grad_fn, "_saved_input_scale"))
        saved_scale: float = float(getattr(self._grad_fn, "_saved_scale"))
        saved_self: Tensor = getattr(self._grad_fn, "_saved_self")
        # ensure proper tensor configuration
        saved_self = saved_self.to(dtype=self._dtype, device=self._device)
        getattr(saved_self, "_fix_weakref")()
        # save context
        context: dict[str, Any] = dict()
        context["saved_alpha"] = saved_alpha
        context["saved_input_scale"] = saved_input_scale
        context["saved_scale"] = saved_scale
        context["saved_self"] = saved_self
        self._context = context
        # process context
        self._process_context()
        return None

    def _process_context(self) -> None:
        # checks
        assert self._context is not None
        # load context
        saved_alpha: float = self._context["saved_alpha"]
        saved_input_scale: float = self._context["saved_input_scale"]
        saved_scale: float = self._context["saved_scale"]
        saved_self: Tensor = self._context["saved_self"]
        # process context
        input: Tensor = denull_tensor(
            tensor=saved_self, dtype=self._dtype, device=self._device
        )
        condition: Tensor = input > 0
        # Note. SELU is an ELU with scaled output
        alpha_exp_input: Tensor
        alpha_exp_input = saved_alpha * torch.exp(input=(saved_input_scale * input))
        # save processed context
        processed_context: dict[str, Any] = dict()
        processed_context["alpha"] = saved_alpha
        processed_context["condition"] = condition
        processed_context["input"] = input
        processed_context["input_scale"] = saved_input_scale
        processed_context["scale"] = saved_scale
        processed_context["alpha_exp_input"] = alpha_exp_input
        self._processed_context = processed_context

        return None

    def _compute_internal_0(self, order: int) -> IDData:
        assert self._processed_context is not None
        ### Checks
        assert order >= 1

        ### Read context
        condition: Tensor = self._processed_context["condition"]
        input_scale: float = self._processed_context["input_scale"]
        scale: float = self._processed_context["scale"]
        alpha_exp_input: Tensor = self._processed_context["alpha_exp_input"]

        ### Carry out instrumental operations
        # declare info about internal derivative shape & values
        internal_shape: list[int] = list(alpha_exp_input.shape)
        internal_independencies: list[bool] = [True for _ in alpha_exp_input.shape]
        # create dummy tensors with zero and one values
        t0: Tensor = torch.zeros(size=(1,), dtype=self._dtype, device=self._device)
        t1: Tensor = torch.ones(size=(1,), dtype=self._dtype, device=self._device)

        ### Instantiate internal derivative derivative
        derivative: Tensor = torch.where(
            condition=condition,
            input=(scale * t1 if order == 1 else t0),
            other=(scale * input_scale**order) * alpha_exp_input,
        )

        ### Create einstein notation
        ndim: int = alpha_exp_input.ndim
        einstein_external: Tuple[int, ...] = tuple(range(ndim))
        einstein_internal: Tuple[int, ...] = tuple(range(ndim))
        einstein_composed: Tuple[Tuple[int, ...], ...]
        einstein_composed = tuple(tuple(range(ndim)) for _ in range(order))
        einstein_notation: Notation = []
        einstein_notation.append(
            (
                einstein_external,
                einstein_internal,
            )
        )
        einstein_notation.append(tuple(einstein_composed))
        einstein_notation.append(
            (tuple(internal_shape), tuple(internal_independencies))
        )

        return (derivative, einstein_notation)

    def compute_internal(self, out_id: int, inp_id: Tuple[int, ...]) -> IDData:
        ID_data: IDData
        if out_id == 0 and all(i == 0 for i in inp_id):
            order: int = len(inp_id)
            ID_data = self._compute_internal_0(order=order)
        else:
            ID_data = (None, None)
        return ID_data
