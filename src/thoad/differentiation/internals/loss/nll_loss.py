# Standard Library Dependencies
from typing import Any, Tuple

# PyTorch dependencies
import torch
from torch import Tensor

# Internal dependencies
from thoad.differentiation.internals.base import ContractiveFunction
from thoad.differentiation.internals.utils.denull import denull_tensor
from thoad.differentiation.internals.utils.recalibration import decode_signed
from thoad.typing import Shape, Indep, Notation, IDData


class NllLossXBackward0(ContractiveFunction):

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
        dim: int = self._processed_context["dim"]
        reduce: bool = self._processed_context["reduce"]
        weight: Tensor = self._processed_context["weight"]
        # initialize shape and indep projections
        projected_shape: Shape
        projected_indep: Indep
        if reduce or weight.ndim == 1:
            projected_shape = tuple()
            projected_indep = tuple(None for _ in indep)
        else:
            projected_shape = tuple(sz for d, sz in enumerate(weight.shape) if d != dim)
            projected_indep = indep
            assert tuple(shape) == projected_shape
        # save as class attributes
        self._shape0 = projected_shape
        return (projected_shape, projected_indep)

    def _extract_context(self) -> None:
        # extract info
        saved_ignore_index: int = getattr(self._grad_fn, "_saved_ignore_index")
        saved_reduction: int = getattr(self._grad_fn, "_saved_reduction")
        saved_self: Tensor = getattr(self._grad_fn, "_saved_self")
        saved_target: Tensor = getattr(self._grad_fn, "_saved_target")
        saved_total_weight: Tensor = getattr(self._grad_fn, "_saved_total_weight")
        saved_weight: Tensor = getattr(self._grad_fn, "_saved_weight")
        # ensure proper tensor configuration
        if saved_self is not None:
            saved_self = saved_self.to(dtype=self._dtype, device=self._device)
            getattr(saved_self, "_fix_weakref")()
        if saved_target is not None:
            saved_target = saved_target.to(dtype=torch.long, device=self._device)
            getattr(saved_target, "_fix_weakref")()
        if saved_total_weight is not None:
            saved_total_weight = saved_total_weight.to(
                dtype=self._dtype, device=self._device
            )
            getattr(saved_total_weight, "_fix_weakref")()
        if saved_weight is not None:
            saved_weight = saved_weight.to(dtype=self._dtype, device=self._device)
            getattr(saved_weight, "_fix_weakref")()
        # save context
        context: dict[str, Any] = dict()
        context["saved_ignore_index"] = saved_ignore_index
        context["saved_reduction"] = saved_reduction
        context["saved_self"] = saved_self
        context["saved_target"] = saved_target
        context["saved_total_weight"] = saved_total_weight
        context["saved_weight"] = saved_weight
        self._context = context
        # process context
        self._process_context()
        return None

    def _process_context(self) -> None:
        # checks
        assert self._context is not None
        # load context
        saved_ignore_index: int = self._context["saved_ignore_index"]
        saved_reduction: int = self._context["saved_reduction"]
        saved_self: Tensor = self._context["saved_self"]
        saved_target: Tensor = self._context["saved_target"]
        saved_total_weight: Tensor = self._context["saved_total_weight"]
        saved_weight: Tensor = self._context["saved_weight"]
        # process context
        target: Tensor = denull_tensor(
            tensor=saved_target, dtype=torch.long, device=self._device
        )
        reduce: bool = saved_reduction in (1, 2)
        input_shape: Shape = tuple(saved_self.shape)
        dim: int = 1 if len(input_shape) > 1 else 0
        # the loss is a sum of the inputs selected by the target, multiplied by a weight
        valid: Tensor = target != decode_signed(value=saved_ignore_index)
        if len(input_shape) > 1:
            target = target.unsqueeze(dim=dim)
            valid = valid.unsqueeze(dim=dim)
        safe_target: Tensor = torch.where(valid, target, torch.zeros_like(target))
        class_weight: Tensor = torch.ones(
            size=(input_shape[dim],), dtype=self._dtype, device=self._device
        )
        if saved_weight is not None:
            class_weight = saved_weight
        selected_weight: Tensor = -class_weight[safe_target] * valid
        if saved_reduction == 1:
            selected_weight = selected_weight / saved_total_weight
        weight: Tensor = torch.zeros(
            size=input_shape, dtype=self._dtype, device=self._device
        )
        weight = weight.scatter(dim=dim, index=safe_target, src=selected_weight)
        # save processed context
        processed_context: dict[str, Any] = dict()
        processed_context["dim"] = dim
        processed_context["reduce"] = reduce
        processed_context["weight"] = weight
        self._processed_context = processed_context

        return None

    def _compute_internal_0_0(self) -> IDData:
        assert self._processed_context is not None
        ### Read context
        dim: int = self._processed_context["dim"]
        reduce: bool = self._processed_context["reduce"]
        weight: Tensor = self._processed_context["weight"]

        ### Carry out instrumental operations
        ndim: int = weight.ndim
        external_indices: list[int] = list()
        if not reduce:
            external_indices = [d for d in range(ndim) if d != dim]

        ### Instantiate derivative
        derivative: Tensor = weight

        ### Create einstein notation
        einstein_external: Tuple[int, ...] = tuple(external_indices)
        einstein_internal: Tuple[int, ...] = tuple(range(ndim))
        einstein_composed: Tuple[Tuple[int, ...], ...]
        einstein_composed = (tuple(range(ndim)),)
        einstein_notation: Notation = list()
        einstein_notation.append((einstein_external, einstein_internal))
        einstein_notation.append(tuple(einstein_composed))
        einstein_notation.append(
            (tuple(weight.shape), tuple(True for _ in weight.shape))
        )

        return (derivative, einstein_notation)

    def compute_internal(self, out_id: int, inp_id: Tuple[int, ...]) -> IDData:
        assert self._shape0 is not None
        assert self._processed_context is not None
        ID_data: IDData = (None, None)
        match (out_id, tuple(inp_id)):
            case (0, (0,)):
                ID_data = self._compute_internal_0_0()

        return ID_data


class NllLoss2DXBackward0(NllLossXBackward0):

    pass
