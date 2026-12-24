# Standard Library Dependencies
from typing import Any, Tuple

# PyTorch dependencies
import torch
from torch import Tensor

# Internal dependencies
from thoad.differentiation.internals.base import ContractiveFunction
from thoad.differentiation.internals.utils.denull import denull_tensor
from thoad.differentiation.internals.utils.derivate import cumprod_derivate
from thoad.differentiation.internals.utils.recalibration import recalibrate_dim
from thoad.typing import Shape, Indep, Notation, IDData


class CumprodXBackward0(ContractiveFunction):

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
        input: Tensor = self._processed_context["input"]
        # initialize shape and indep projections
        projected_shape: Shape = tuple(input.shape)
        projected_indep: Indep = indep
        assert tuple(shape) == projected_shape
        # desindep the accumulated dimension
        projected_indep = tuple(d if d != dim else None for d in projected_indep)
        # save as class attributes
        self._shape0 = projected_shape
        return (projected_shape, projected_indep)

    def _extract_context(self) -> None:
        # extract info
        saved_dim: int = getattr(self._grad_fn, "_saved_dim")
        saved_self: Tensor = getattr(self._grad_fn, "_saved_self")
        # ensure proper tensor configuration
        if saved_self is not None:
            saved_self = saved_self.to(dtype=self._dtype, device=self._device)
            getattr(saved_self, "_fix_weakref")()
        # save context
        context: dict[str, Any] = dict()
        context["saved_dim"] = saved_dim
        context["saved_self"] = saved_self
        self._context = context
        # process context
        self._process_context()
        return None

    def _process_context(self) -> None:
        # checks
        assert self._context is not None
        # load context
        saved_dim: int = self._context["saved_dim"]
        saved_self: Tensor = self._context["saved_self"]
        # process context
        input: Tensor = denull_tensor(
            tensor=saved_self, dtype=self._dtype, device=self._device
        )
        dim: int = recalibrate_dim(dim=saved_dim, shape=input.shape)
        # save processed context
        processed_context: dict[str, Any] = dict()
        processed_context["input"] = input
        processed_context["dim"] = dim
        self._processed_context = processed_context

        return None

    def _compute_internal_0(self, order: int) -> IDData:
        assert self._processed_context is not None
        assert self._shape0 is not None
        ### Read context
        dim: int = self._processed_context["dim"]
        input: Tensor = self._processed_context["input"]

        ### Carry out instrumental operations
        ndim: int = input.ndim
        dim_size: int = input.shape[dim]
        # treat batch dims
        batch_range: Tuple[int, ...] = tuple(d for d in range(ndim) if d != dim)
        batch_shape: list[int] = [sz for i, sz in enumerate(input.shape) if i != dim]
        # arange einsum indices
        dual_range: list[int] = [d for d in range(ndim, ndim + order)]
        internal_indices: list[int] = [*batch_range, dim, *dual_range]
        composed_indices: list[Tuple[int, ...]] = list()
        for i in dual_range:
            composed_indices.append(tuple(d if d != dim else i for d in range(ndim)))
        # declare info about internal derivative shape & values
        internal_shape: list[int] = [*batch_shape, *((dim_size,) * (1 + order))]
        internal_independencies: list[bool] = [True for _ in batch_shape]
        internal_independencies.extend([False for _ in range(order + 1)])

        ### Instantiate derivative
        derivative: Tensor = cumprod_derivate(input=input, dim=dim, order=order)

        ### Create einstein notation
        einstein_external: Tuple[int, ...] = tuple(range(ndim))
        einstein_internal: Tuple[int, ...] = tuple(internal_indices)
        einstein_composed: Tuple[Tuple[int, ...], ...] = tuple(composed_indices)
        einstein_notation: Notation = list()
        einstein_notation.append((einstein_external, einstein_internal))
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
