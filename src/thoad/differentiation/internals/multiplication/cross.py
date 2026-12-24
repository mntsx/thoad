# Standard Library Dependencies
from typing import Any, Tuple

# PyTorch dependencies
import torch
from torch import Tensor

# Internal dependencies
from thoad.differentiation.internals.base import ContractiveFunction
from thoad.differentiation.internals.utils.denull import denull_tensor
from thoad.differentiation.internals.utils.recalibration import recalibrate_dim
from thoad.typing import Shape, Indep, Notation, IDData


class LinalgCrossXBackward0(ContractiveFunction):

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
        assert inp_id in (0, 1)
        saved_dim: int = self._processed_context["saved_dim"]
        # initialize shape and indep projections
        projected_shape: Shape = shape
        projected_indep: Indep = indep
        # desindep the contracted dimension
        dim: int = recalibrate_dim(dim=saved_dim, shape=shape)
        assert shape[dim] == 3
        projected_indep = tuple(d if d != dim else None for d in projected_indep)
        # save as class attributes
        self._shape0 = projected_shape
        return (projected_shape, projected_indep)

    def _extract_context(self) -> None:
        # extract info
        saved_dim: int = getattr(self._grad_fn, "_saved_dim")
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
        context["saved_dim"] = saved_dim
        context["saved_other"] = saved_other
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
        saved_other: Tensor = self._context["saved_other"]
        saved_self: Tensor = self._context["saved_self"]
        # process context
        other: Tensor = denull_tensor(
            tensor=saved_other, dtype=self._dtype, device=self._device
        )
        input: Tensor = denull_tensor(
            tensor=saved_self, dtype=self._dtype, device=self._device
        )
        # coefficients of the product: output[i] = coefficients[i, j, k] * x[j] * y[k]
        levi_civita: Tensor = torch.zeros(
            size=(3, 3, 3), dtype=self._dtype, device=self._device
        )
        for i in range(3):
            levi_civita[i, (i + 1) % 3, (i + 2) % 3] = 1.0
            levi_civita[i, (i + 2) % 3, (i + 1) % 3] = -1.0
        # save processed context
        processed_context: dict[str, Any] = dict()
        processed_context["other"] = other
        processed_context["input"] = input
        processed_context["saved_dim"] = saved_dim
        processed_context["levi_civita"] = levi_civita
        self._processed_context = processed_context

        return None

    def _compute_internal_first(self, inp_id: int) -> IDData:
        assert self._processed_context is not None
        assert self._shape0 is not None
        ### Read context
        saved_dim: int = self._processed_context["saved_dim"]
        peer: Tensor = self._processed_context["other" if inp_id == 0 else "input"]
        levi_civita: Tensor = self._processed_context["levi_civita"]

        ### Carry out instrumental operations
        ndim: int = len(self._shape0)
        dim: int = recalibrate_dim(dim=saved_dim, shape=self._shape0)
        batch_range: Tuple[int, ...] = tuple(d for d in range(ndim) if d != dim)
        batch_shape: Tuple[int, ...] = tuple(self._shape0[d] for d in batch_range)
        # place at the end the output index, the index of the input & the index of its peer
        coefficients: Tensor = levi_civita
        if inp_id == 1:
            coefficients = levi_civita.transpose(1, 2)
        rows: Tensor = peer.broadcast_to(size=self._shape0).movedim(dim, -1)

        ### Instantiate derivative
        derivative: Tensor = torch.einsum("ijk,...k->...ij", coefficients, rows)

        ### Create einstein notation
        einstein_external: Tuple[int, ...] = tuple(range(ndim))
        einstein_internal: Tuple[int, ...] = (*batch_range, dim, ndim)
        einstein_composed: Tuple[Tuple[int, ...], ...]
        einstein_composed = (tuple(d if d != dim else ndim for d in range(ndim)),)
        internal_independencies: Tuple[bool, ...]
        internal_independencies = (*(True for _ in batch_shape), False, False)
        einstein_notation: Notation = list()
        einstein_notation.append((einstein_external, einstein_internal))
        einstein_notation.append(tuple(einstein_composed))
        einstein_notation.append(((*batch_shape, 3, 3), internal_independencies))

        return (derivative, einstein_notation)

    def _compute_internal_second(self, inverted: bool) -> IDData:
        assert self._processed_context is not None
        assert self._shape0 is not None
        ### Read context
        saved_dim: int = self._processed_context["saved_dim"]
        levi_civita: Tensor = self._processed_context["levi_civita"]

        ### Carry out instrumental operations
        ndim: int = len(self._shape0)
        dim: int = recalibrate_dim(dim=saved_dim, shape=self._shape0)

        ### Instantiate derivative
        derivative: Tensor = levi_civita
        if inverted:
            derivative = levi_civita.transpose(1, 2)

        ### Create einstein notation
        einstein_external: Tuple[int, ...] = tuple(range(ndim))
        einstein_internal: Tuple[int, ...] = (dim, ndim, ndim + 1)
        einstein_composed: Tuple[Tuple[int, ...], ...]
        einstein_composed = (
            tuple(d if d != dim else ndim for d in range(ndim)),
            tuple(d if d != dim else (ndim + 1) for d in range(ndim)),
        )
        einstein_notation: Notation = list()
        einstein_notation.append((einstein_external, einstein_internal))
        einstein_notation.append(tuple(einstein_composed))
        einstein_notation.append(((3, 3, 3), (False, False, False)))

        return (derivative, einstein_notation)

    def compute_internal(self, out_id: int, inp_id: Tuple[int, ...]) -> IDData:
        assert self._shape0 is not None
        assert self._processed_context is not None
        ID_data: IDData = (None, None)
        match (out_id, tuple(inp_id)):
            case (0, (0,)):
                ID_data = self._compute_internal_first(inp_id=0)
            case (0, (1,)):
                ID_data = self._compute_internal_first(inp_id=1)
            case (0, (0, 1)):
                ID_data = self._compute_internal_second(inverted=False)
            case (0, (1, 0)):
                ID_data = self._compute_internal_second(inverted=True)

        return ID_data
