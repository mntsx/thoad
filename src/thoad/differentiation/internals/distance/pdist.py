# Standard Library Dependencies
from typing import Any, Tuple, Union

# PyTorch dependencies
import torch
from torch import Tensor

# Internal dependencies
from thoad.differentiation.internals.base import ContractiveFunction
from thoad.differentiation.internals.utils.denull import denull_tensor
from thoad.differentiation.internals.utils.derivate import reduced_norm_derivate
from thoad.typing import Shape, Indep, Notation, IDData


class PdistXBackward0(ContractiveFunction):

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
        output: Tensor = self._processed_context["output"]
        # initialize shape and indep projections
        projected_shape: Shape = tuple(output.shape)
        assert tuple(shape) == projected_shape
        # every row is related to many distances
        projected_indep: Indep = tuple(None for _ in indep)
        # save as class attributes
        self._shape0 = projected_shape
        return (projected_shape, projected_indep)

    def _extract_context(self) -> None:
        # extract info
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
        # save processed context
        processed_context: dict[str, Any] = dict()
        processed_context["output"] = output
        processed_context["input"] = input
        processed_context["exponent"] = exponent
        self._processed_context = processed_context

        return None

    def _compute_internal_0(self, order: int) -> IDData:
        assert self._processed_context is not None
        ### Read context
        exponent: float = self._processed_context["exponent"]
        input: Tensor = self._processed_context["input"]
        output: Tensor = self._processed_context["output"]

        ### Carry out instrumental operations
        N: int
        M: int
        N, M = input.shape
        # signed selection of the pair of rows involved in each distance
        rows: Tensor = torch.triu_indices(N, N, offset=1, device=self._device)
        identity: Tensor = torch.eye(n=N, dtype=self._dtype, device=self._device)
        selection: Tensor = identity[rows[0]] - identity[rows[1]]
        # derivative with respect to the differences
        norm_derivative: Union[None, Tensor] = reduced_norm_derivate(
            tensor=(input[rows[0]] - input[rows[1]]),
            norm=output,
            exponent=exponent,
            order=order,
        )
        if norm_derivative is None:
            return (None, None)
        # arange einsum indices (0 -> distance, 1 + 2i -> row, 2 + 2i -> column)
        cols_indices: list[int] = [2 + 2 * i for i in range(order)]
        einsum_args: list[Any] = [norm_derivative, [0, *cols_indices]]
        for i in range(order):
            einsum_args.extend([selection, [0, 1 + 2 * i]])
        internal_indices: list[int] = list(range(1 + 2 * order))
        internal_shape: list[int] = [output.numel(), *((N, M) * order)]

        ### Instantiate derivative
        derivative: Tensor = torch.einsum(*einsum_args, internal_indices)

        ### Create einstein notation
        einstein_external: Tuple[int, ...] = (0,)
        einstein_internal: Tuple[int, ...] = tuple(internal_indices)
        einstein_composed: Tuple[Tuple[int, ...], ...]
        einstein_composed = tuple((1 + 2 * i, 2 + 2 * i) for i in range(order))
        einstein_notation: Notation = list()
        einstein_notation.append((einstein_external, einstein_internal))
        einstein_notation.append(tuple(einstein_composed))
        einstein_notation.append(
            (tuple(internal_shape), tuple(False for _ in internal_shape))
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
