# Standard Library Dependencies
import math
from typing import Any, Sequence, Tuple, Union
from abc import ABC, abstractmethod

# PyTorch dependencies
import torch
from torch import Tensor

# Internal dependencies
import thoad.config as config
from thoad.typing import (
    AutogradFunction,
    Indep,
    IDData,
    Notation,
    Shape,
    StaticEDData,
)


class ExtendedAutogradFunction(ABC):

    schwarz: bool = True

    def __init__(
        self,
        grad_fn: AutogradFunction,
        order: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:

        # plain attributes
        self._grad_fn: AutogradFunction = grad_fn
        self._order: int = order
        self._dtype: torch.dtype = dtype
        self._device: torch.device = device

        # processed attributes
        self._method: Tuple[str, ...]  # Override
        self._nin: int  # Override
        self._nout: int  # Override
        self._context: Union[None, dict[str, Any]] = None
        self._processed_context: Union[None, dict[str, Any]] = None
        self._shape0: Shape  # define in check_shape

        # context initialization
        self._extract_context()

        return None

    @property
    def name(self) -> str:
        return "ExtendedAutogradFunction"

    @property
    def method(self) -> Tuple[str, ...]:
        return self._method

    @property
    def grad_fn(self) -> AutogradFunction:
        return self._grad_fn

    @property
    def context(self) -> dict[str, Any]:
        assert self._context is not None
        return self._context

    @abstractmethod
    def check_shape(
        self,
        out_id: int,
        inp_id: int,
        shape: Shape,
        indep: Indep,
        crossed: bool,
    ) -> Tuple[Shape, Indep]:
        pass
        #   1. Runs checks on shape:
        #      - some XAFs may have an exact defined shape
        #      - some XAFs may have no requirement on shape
        #      - soma XAFs may have some (but not complete) requirements on shape
        #   2. Calculate closest feasible shape and returns it

    @abstractmethod
    def _extract_context(self) -> None:
        pass
        #   1. Obtains all possible context data
        #   2. Returns each context data object (or None, if not available)

    @abstractmethod
    def _process_context(self) -> None:
        assert self._context is not None
        #   Process context to extract data for computation of internals
        #   Returns resulting objects & tuple indicating which inputs require grad


class DirectFunction(ExtendedAutogradFunction):

    def __init__(
        self,
        grad_fn: AutogradFunction,
        order: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__(grad_fn=grad_fn, order=order, dtype=dtype, device=device)
        self._indeps: list[Union[None, Indep]]
        self._method: Tuple[str, ...] = ("direct",)
        return None

    def _check_transform(
        self,
        derivative: Tensor,
        shapes: Tuple[Shape, ...],
        indeps: Tuple[Indep, ...],
        out_id: Tuple[Union[None, int], ...],
        inp_id: Tuple[Union[None, int], ...],
    ) -> None:
        # check length coherence between shapes and indeps
        assert len(indeps) == len(shapes)
        # check coherence between saved and received indeps
        order: int = len(indeps)
        unique_input_count: int = len(self._indeps)
        assert all(ii in range(unique_input_count) for ii in inp_id if ii is not None)
        # check alignment between output id & input id
        for i in range(order):
            oo: Union[None, int] = out_id[i]
            ii: Union[None, int] = inp_id[i]
            if ii is not None:
                _indep: Union[None, Indep] = self._indeps[ii]
                assert _indep is not None
                assert tuple(indeps[i]) == tuple(_indep)
                assert oo is not None
            else:
                assert oo is None
        # check the derivative shape matches the expected
        distributed_shapes: list[list[int]] = [list() for _ in shapes]
        for (
            i,
            (shape, indep),
        ) in enumerate(zip(shapes, indeps)):
            for j, sz in enumerate(shape):
                if j not in indep:
                    distributed_shapes[i].append(sz)
        indep_sizes: list[int] = list()
        for i, row in enumerate(zip(*indeps)):
            row_sizes: list[int]
            row_sizes = [shapes[j][d] for j, d in enumerate(row) if d is not None]
            indep_sizes.append(max([1, *row_sizes]))
        XX: int = derivative.shape[0]
        flat_distributed: list[int] = [ii for i in distributed_shapes for ii in i]
        expected_shape: Tuple[int, ...] = (XX, *indep_sizes, *flat_distributed)
        assert derivative.shape == expected_shape

        return None

    @abstractmethod
    def transform(
        self,
        derivative: Tensor,
        shapes: Tuple[Shape, ...],
        indeps: Tuple[Indep, ...],
        out_id: Tuple[Union[None, int], ...],
        inp_id: Tuple[Union[None, int], ...],
    ) -> StaticEDData:
        pass  # TODO


class ContractiveFunction(ExtendedAutogradFunction):

    def __init__(
        self,
        grad_fn: AutogradFunction,
        order: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__(grad_fn=grad_fn, order=order, dtype=dtype, device=device)
        self._method: Tuple[str, ...] = ("contractive",)
        return None

    def __getitem__(self, index: Tuple[int, Tuple[int, ...]]) -> IDData:
        assert isinstance(index[0], int)
        assert isinstance(index[1], Sequence)
        assert all(isinstance(i, int) for i in index[1])
        return self.compute_internal(out_id=index[0], inp_id=index[1])

    @abstractmethod
    def compute_internal(self, out_id: int, inp_id: Tuple[int, ...]) -> IDData:
        self._process_context()
        # Computes internal derivative for a specific pair of:
        #   1 external variable
        #   N internal variables


class ElementwiseFunction(ContractiveFunction):
    """
    Function whose output elements depend only on the elements that occupy the same
    position in the (broadcasted) inputs. Subclasses define `_compute_derivative`.
    """

    _nin: int = 1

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
        assert inp_id in range(self._nin)
        # initialize shape and indep projections
        projected_shape: Shape = shape
        projected_indep: Indep = indep
        # project indep if necesary
        #   -> no need for projection, shape is returned unchanged
        # save as class attributes
        self._shape0 = projected_shape
        return (projected_shape, projected_indep)

    @abstractmethod
    def _compute_derivative(self, orders: Tuple[int, ...]) -> Union[None, Tensor]:
        pass
        #   Computes the derivative of each output element, differentiating orders[i]
        #   times with respect to the i-th input. Returns a tensor broadcastable to
        #   the output shape (or None, if the derivative is null)

    def compute_internal(self, out_id: int, inp_id: Tuple[int, ...]) -> IDData:
        assert self._shape0 is not None
        assert self._processed_context is not None
        orders: Tuple[int, ...] = tuple(inp_id.count(i) for i in range(self._nin))
        if out_id != 0 or sum(orders) != len(inp_id):
            return (None, None)

        ### Instantiate derivative
        derivative: Union[None, Tensor] = self._compute_derivative(orders=orders)
        if derivative is None:
            return (None, None)
        derivative = derivative.broadcast_to(size=self._shape0)

        ### Create einstein notation
        ndim: int = len(self._shape0)
        einstein_external: Tuple[int, ...] = tuple(range(ndim))
        einstein_internal: Tuple[int, ...] = tuple(range(ndim))
        einstein_composed: Tuple[Tuple[int, ...], ...]
        einstein_composed = tuple(tuple(range(ndim)) for _ in inp_id)
        einstein_notation: Notation = list()
        einstein_notation.append((einstein_external, einstein_internal))
        einstein_notation.append(tuple(einstein_composed))
        einstein_notation.append(
            (tuple(self._shape0), tuple(True for _ in self._shape0))
        )

        return (derivative, einstein_notation)


class ReductionFunction(ContractiveFunction):
    """
    Function that maps each row of the input (elements along the reduced dimensions) to
    a scalar. Subclasses must set `dims`, `keepdim` and `input_shape` in the processed
    context and define `_compute_derivative`.
    """

    _nout: int = 1

    def check_shape(
        self,
        out_id: int,
        inp_id: int,
        shape: Shape,
        indep: Indep,
        crossed: bool,
    ) -> Tuple[Shape, Indep]:
        assert self._processed_context is not None
        assert out_id in range(self._nout)
        assert inp_id == 0
        dims: Tuple[int, ...] = self._processed_context["dims"]
        keepdim: bool = self._processed_context["keepdim"]
        input_shape: Shape = self._processed_context["input_shape"]
        # initialize shape and indep projections
        projected_shape: Shape = tuple(
            sz if d not in dims else 1
            for d, sz in enumerate(input_shape)
            if d not in dims or keepdim
        )
        projected_indep: Indep = indep
        # project indep if necesary
        if len(projected_shape) == 0:
            projected_indep = tuple(None for _ in indep)
        else:
            assert tuple(shape) == projected_shape
        # desindep the reduced dimensions
        if keepdim:
            projected_indep = tuple(
                d if d not in dims else None for d in projected_indep
            )
        # save as class attributes
        self._shape0 = projected_shape
        return (projected_shape, projected_indep)

    def _flatten_rows(self, tensor: Tensor) -> Tensor:
        """
        Arange a tensor with the shape of the input as a matrix of shape (B, N).
        """
        assert self._processed_context is not None
        dims: Tuple[int, ...] = self._processed_context["dims"]
        batch_dims: list[int] = [d for d in range(tensor.ndim) if d not in dims]
        batch_size: int = math.prod(tensor.shape[d] for d in batch_dims)
        return tensor.permute((*batch_dims, *dims)).reshape(batch_size, -1)

    @abstractmethod
    def _compute_derivative(self, out_id: int, order: int) -> Union[None, Tensor]:
        pass
        #   Computes the derivative of each reduced row. Returns a tensor of shape
        #   (B, N, ..., N) (or None, if the derivative is null)

    def compute_internal(self, out_id: int, inp_id: Tuple[int, ...]) -> IDData:
        assert self._shape0 is not None
        assert self._processed_context is not None
        if out_id not in range(self._nout) or any(i != 0 for i in inp_id):
            return (None, None)
        ### Read context
        dims: Tuple[int, ...] = self._processed_context["dims"]
        keepdim: bool = self._processed_context["keepdim"]
        input_shape: Shape = self._processed_context["input_shape"]

        ### Carry out instrumental operations
        ndim: int = len(input_shape)
        order: int = len(inp_id)
        external_indices: list[int]
        external_indices = [d for d in range(ndim) if d not in dims or keepdim]
        internal_indices: list[int] = [*external_indices]
        composed_indices: list[Tuple[int, ...]] = list()
        for i in range(order):
            offset: int = ndim + i * len(dims)
            dual_range: Tuple[int, ...] = tuple(range(offset, offset + len(dims)))
            internal_indices.extend(dual_range)
            composed_indices.append(
                tuple(
                    dual_range[dims.index(d)] if d in dims else d for d in range(ndim)
                )
            )
        # declare info about internal derivative shape & values
        reduced_shape: Tuple[int, ...] = tuple(input_shape[d] for d in dims)
        internal_shape: Tuple[int, ...] = (*self._shape0, *(reduced_shape * order))
        internal_independencies: list[bool] = [True for _ in self._shape0]
        internal_independencies.extend([False for _ in reduced_shape * order])

        ### Instantiate derivative
        derivative: Union[None, Tensor]
        derivative = self._compute_derivative(out_id=out_id, order=order)
        if derivative is None:
            return (None, None)
        derivative = derivative.reshape(internal_shape)

        ### Create einstein notation
        einstein_external: Tuple[int, ...] = tuple(external_indices)
        einstein_internal: Tuple[int, ...] = tuple(internal_indices)
        einstein_composed: Tuple[Tuple[int, ...], ...] = tuple(composed_indices)
        einstein_notation: Notation = list()
        einstein_notation.append((einstein_external, einstein_internal))
        einstein_notation.append(tuple(einstein_composed))
        einstein_notation.append((internal_shape, tuple(internal_independencies)))

        return (derivative, einstein_notation)


class AffineProductFunction(ContractiveFunction):
    """
    Function with the form beta * input + alpha * (factor1 @ factor2), where the product
    is described by the einsum indices of the output and both factors. Subclasses must
    set `alpha`, `beta`, `factor1` and `factor2` in the processed context.
    """

    _output_indices: Tuple[int, ...]  # Override
    _factor1_indices: Tuple[int, ...]  # Override
    _factor2_indices: Tuple[int, ...]  # Override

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
        assert inp_id in (0, 1, 2)
        assert len(shape) == len(self._output_indices)
        # initialize shape and indep projections
        projected_shape: Shape = shape
        projected_indep: Indep = indep
        # save as class attributes
        self._shape0 = projected_shape
        # adjust projected_indep to input
        if inp_id != 0:
            factor_indices: Tuple[int, ...]
            factor_indices = (self._factor1_indices, self._factor2_indices)[inp_id - 1]
            projected_indep = tuple(
                (
                    d
                    if d is not None and self._output_indices[d] in factor_indices
                    else None
                )
                for d in projected_indep
            )
        return (projected_shape, projected_indep)

    def _create_notation(
        self,
        internal_indices: Tuple[int, ...],
        composed_indices: Tuple[Tuple[int, ...], ...],
        internal_shape: Shape,
    ) -> Notation:
        einstein_notation: Notation = list()
        einstein_notation.append((self._output_indices, internal_indices))
        einstein_notation.append(composed_indices)
        einstein_notation.append(
            (tuple(internal_shape), tuple(False for _ in internal_shape))
        )
        return einstein_notation

    def _compute_internal_0_0(self) -> IDData:
        assert self._processed_context is not None
        ### Read context
        beta: float = self._processed_context["beta"]

        ### Instantiate derivative
        derivative: Tensor = torch.full(
            size=self._shape0, fill_value=beta, dtype=self._dtype, device=self._device
        )

        ### Create einstein notation
        einstein_notation: Notation = self._create_notation(
            internal_indices=self._output_indices,
            composed_indices=(self._output_indices,),
            internal_shape=self._shape0,
        )

        return (derivative, einstein_notation)

    def _compute_internal_0_1(self) -> IDData:
        assert self._processed_context is not None
        ### Read context
        alpha: float = self._processed_context["alpha"]
        factor2: Tensor = self._processed_context["factor2"]

        ### Instantiate derivative
        derivative: Tensor = alpha * factor2

        ### Create einstein notation
        einstein_notation: Notation = self._create_notation(
            internal_indices=self._factor2_indices,
            composed_indices=(self._factor1_indices,),
            internal_shape=tuple(factor2.shape),
        )

        return (derivative, einstein_notation)

    def _compute_internal_0_2(self) -> IDData:
        assert self._processed_context is not None
        ### Read context
        alpha: float = self._processed_context["alpha"]
        factor1: Tensor = self._processed_context["factor1"]

        ### Instantiate derivative
        derivative: Tensor = alpha * factor1

        ### Create einstein notation
        einstein_notation: Notation = self._create_notation(
            internal_indices=self._factor1_indices,
            composed_indices=(self._factor2_indices,),
            internal_shape=tuple(factor1.shape),
        )

        return (derivative, einstein_notation)

    def _compute_crossed_internal(self, inverted: bool) -> IDData:
        assert self._processed_context is not None
        ### Read context
        alpha: float = self._processed_context["alpha"]
        factor1: Tensor = self._processed_context["factor1"]

        ### Carry out instrumental operations
        # identify contracted indices
        contracted_indices: list[int]
        contracted_indices = [
            i for i in self._factor1_indices if i not in self._output_indices
        ]
        assert all(i in self._factor2_indices for i in contracted_indices)
        contracted_shape: Tuple[int, ...] = tuple(
            factor1.shape[self._factor1_indices.index(i)] for i in contracted_indices
        )
        # duplicate contracted indices
        offset: int = max(*self._factor1_indices, *self._factor2_indices) + 1
        dual_indices: dict[int, int]
        dual_indices = {i: offset + d for d, i in enumerate(contracted_indices)}
        factor2_indices: Tuple[int, ...]
        factor2_indices = tuple(dual_indices.get(i, i) for i in self._factor2_indices)

        ### Instantiate derivative
        contracted_size: int = math.prod(contracted_shape)
        internal_indices: Tuple[int, ...]
        internal_indices = (*contracted_indices, *dual_indices.values())
        internal_shape: Tuple[int, ...] = contracted_shape * 2
        derivative: Tensor
        derivative = torch.eye(contracted_size, dtype=self._dtype, device=self._device)
        derivative = alpha * derivative.view(size=internal_shape)
        if len(contracted_indices) == 0:
            # the engine ignores tensors without dimensions
            internal_indices = self._output_indices
            internal_shape = self._shape0
            derivative = derivative.expand(size=internal_shape)

        ### Create einstein notation
        composed_indices: Tuple[Tuple[int, ...], ...]
        composed_indices = (self._factor1_indices, factor2_indices)
        einstein_notation: Notation = self._create_notation(
            internal_indices=internal_indices,
            composed_indices=composed_indices[::-1] if inverted else composed_indices,
            internal_shape=internal_shape,
        )

        return (derivative, einstein_notation)

    def compute_internal(self, out_id: int, inp_id: Tuple[int, ...]) -> IDData:
        assert self._shape0 is not None
        assert self._processed_context is not None
        ID_data: IDData = (None, None)
        match (out_id, tuple(inp_id)):
            case (0, (0,)):
                ID_data = self._compute_internal_0_0()
            case (0, (1,)):
                ID_data = self._compute_internal_0_1()
            case (0, (2,)):
                ID_data = self._compute_internal_0_2()
            case (0, (1, 2)):
                ID_data = self._compute_crossed_internal(inverted=False)
            case (0, (2, 1)):
                ID_data = self._compute_crossed_internal(inverted=True)

        return ID_data


class LinearFunction(DirectFunction):
    """
    Linear function of a single input whose transposed map (pullback) can be applied
    directly over the external derivative. Subclasses define `_mixed_dims`, `_pullback`,
    and, if the function modifies the shape, `_input_shape` and `_project_dim`.
    """

    def __init__(
        self,
        grad_fn: AutogradFunction,
        order: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__(grad_fn=grad_fn, order=order, dtype=dtype, device=device)
        self._indeps: list[Union[None, Indep]] = [None]
        return None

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
        # initialize shape and indep projections
        projected_shape: Shape = shape
        projected_indep: Indep = indep
        # save as class attributes
        self._shape0 = projected_shape
        # ensure distribution of the dimensions mixed by the function
        mixed_dims: Tuple[int, ...] = self._mixed_dims()
        projected_indep = tuple(
            d if d not in mixed_dims else None for d in projected_indep
        )
        self._indeps[0] = projected_indep
        return (projected_shape, projected_indep)

    @abstractmethod
    def _mixed_dims(self) -> Tuple[int, ...]:
        pass
        #   Returns the output dimensions that can not be treated as batch dimensions

    @abstractmethod
    def _pullback(self, derivative: Tensor) -> Tensor:
        pass
        #   Applies the transposed map to a tensor with shape (M, *output_shape), where
        #   batch dimensions can have size 1. Returns a tensor (M, *input_shape)

    def _input_shape(self) -> Shape:
        return self._shape0

    def _project_dim(self, dim: int) -> int:
        # position that a (not mixed) output dimension occupies in the input
        return dim

    def _transform_0_0(
        self,
        derivative: Tensor,
        shapes: Tuple[Shape, ...],
        indeps: Tuple[Indep, ...],
        variables: Tuple[int, ...],
    ) -> StaticEDData:
        new_shapes: list[Shape] = list()
        new_indeps: list[Indep] = list()
        position: int = 1 + len(indeps[0])
        for v, (shape, indep) in enumerate(zip(shapes, indeps)):
            new_shape: Shape = shape
            new_indep: Indep = indep
            if v in variables:
                assert tuple(shape) == tuple(self._shape0)
                ### move the distributed dimensions of the partiality to the end
                count: int = sum(d not in indep for d in range(len(shape)))
                source: Tuple[int, ...] = tuple(range(position, position + count))
                target: Tuple[int, ...] = tuple(range(-count, 0))
                derivative = derivative.movedim(source, target)
                rest_shape: Tuple[int, ...]
                rest_shape = tuple(derivative.shape[: derivative.ndim - count])
                view: Tuple[int, ...] = tuple(
                    sz if d not in indep else 1 for d, sz in enumerate(shape)
                )
                ### apply transposed function
                derivative = derivative.reshape(math.prod(rest_shape), *view)
                derivative = self._pullback(derivative=derivative)
                ### restore dimensions
                new_shape = self._input_shape()
                new_indep = tuple(
                    self._project_dim(dim=d) if d is not None else None for d in indep
                )
                distributed_shape: Tuple[int, ...] = tuple(
                    sz for d, sz in enumerate(new_shape) if d not in new_indep
                )
                count = len(distributed_shape)
                source = tuple(range(-count, 0))
                target = tuple(range(position, position + count))
                derivative = derivative.reshape(*rest_shape, *distributed_shape)
                derivative = derivative.movedim(source, target)
            position += sum(d not in new_indep for d in range(len(new_shape)))
            new_shapes.append(new_shape)
            new_indeps.append(new_indep)

        return (derivative, tuple(new_shapes), tuple(new_indeps))

    def transform(
        self,
        derivative: Tensor,
        shapes: Tuple[Shape, ...],
        indeps: Tuple[Indep, ...],
        out_id: Tuple[Union[None, int], ...],
        inp_id: Tuple[Union[None, int], ...],
    ) -> StaticEDData:
        if bool(getattr(config, "DEBUG", False)):
            self._check_transform(
                derivative=derivative,
                shapes=shapes,
                indeps=indeps,
                out_id=out_id,
                inp_id=inp_id,
            )
        assert all(oo in (None, 0) for oo in out_id)
        assert all(ii in (None, 0) for ii in inp_id)
        variables: Tuple[int, ...]
        variables = tuple(i for i, ii in enumerate(inp_id) if ii == 0)
        ED_data: StaticEDData = self._transform_0_0(
            derivative=derivative,
            shapes=shapes,
            indeps=indeps,
            variables=variables,
        )
        return ED_data
