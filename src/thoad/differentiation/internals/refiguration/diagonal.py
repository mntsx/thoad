# Standard Library Dependencies
from typing import Any, Tuple

# PyTorch dependencies
import torch
from torch import Tensor

# Internal dependencies
from thoad.differentiation.internals.base import LinearFunction
from thoad.differentiation.internals.utils.denull import denull_shape
from thoad.differentiation.internals.utils.recalibration import (
    decode_signed,
    recalibrate_dim,
)
from thoad.typing import Shape


class DiagEmbedXBackward0(LinearFunction):

    schwarz: bool = True

    def _extract_context(self) -> None:
        # extract info
        saved_dim1: int = getattr(self._grad_fn, "_saved_dim1")
        saved_dim2: int = getattr(self._grad_fn, "_saved_dim2")
        saved_offset: int = getattr(self._grad_fn, "_saved_offset")
        # ensure proper tensor configuration
        # ...
        # save context
        context: dict[str, Any] = dict()
        context["saved_dim1"] = saved_dim1
        context["saved_dim2"] = saved_dim2
        context["saved_offset"] = saved_offset
        self._context = context
        # process context
        self._process_context()
        return None

    def _process_context(self) -> None:
        # checks
        assert self._context is not None
        # load context
        saved_dim1: int = self._context["saved_dim1"]
        saved_dim2: int = self._context["saved_dim2"]
        saved_offset: int = self._context["saved_offset"]
        # process context
        offset: int = decode_signed(value=saved_offset)
        # save processed context
        processed_context: dict[str, Any] = dict()
        processed_context["dim1"] = saved_dim1
        processed_context["dim2"] = saved_dim2
        processed_context["offset"] = offset
        self._processed_context = processed_context

        return None

    def _input_shape(self) -> Shape:
        assert self._processed_context is not None
        offset: int = self._processed_context["offset"]
        # the last dimension of the input is placed at the diagonal
        dim1: int
        dim2: int
        dim1, dim2 = self._mixed_dims()
        size: int = self._shape0[dim1] - abs(offset)
        batch_shape: Tuple[int, ...] = tuple(
            sz for d, sz in enumerate(self._shape0) if d not in (dim1, dim2)
        )
        return (*batch_shape, size)

    def _project_dim(self, dim: int) -> int:
        assert self._processed_context is not None
        return dim - sum(d < dim for d in self._mixed_dims())

    def _mixed_dims(self) -> Tuple[int, ...]:
        assert self._processed_context is not None
        dim1: int = self._processed_context["dim1"]
        dim2: int = self._processed_context["dim2"]
        return tuple(recalibrate_dim(dim=d, shape=self._shape0) for d in (dim1, dim2))

    def _pullback(self, derivative: Tensor) -> Tensor:
        assert self._processed_context is not None
        offset: int = self._processed_context["offset"]
        dim1: int
        dim2: int
        dim1, dim2 = self._mixed_dims()
        return derivative.diagonal(offset=offset, dim1=(1 + dim1), dim2=(1 + dim2))


class DiagonalXBackward0(LinearFunction):

    schwarz: bool = True

    def _extract_context(self) -> None:
        # extract info
        saved_dim1: int = getattr(self._grad_fn, "_saved_dim1")
        saved_dim2: int = getattr(self._grad_fn, "_saved_dim2")
        saved_offset: int = getattr(self._grad_fn, "_saved_offset")
        saved_self_sym_sizes: Tuple[int, ...] = getattr(
            self._grad_fn, "_saved_self_sym_sizes"
        )
        # ensure proper tensor configuration
        # ...
        # save context
        context: dict[str, Any] = dict()
        context["saved_dim1"] = saved_dim1
        context["saved_dim2"] = saved_dim2
        context["saved_offset"] = saved_offset
        context["saved_self_sym_sizes"] = saved_self_sym_sizes
        self._context = context
        # process context
        self._process_context()
        return None

    def _process_context(self) -> None:
        # checks
        assert self._context is not None
        # load context
        saved_dim1: int = self._context["saved_dim1"]
        saved_dim2: int = self._context["saved_dim2"]
        saved_offset: int = self._context["saved_offset"]
        saved_self_sym_sizes: Tuple[int, ...] = self._context["saved_self_sym_sizes"]
        # process context
        offset: int = decode_signed(value=saved_offset)
        input_shape: Shape = denull_shape(shape=saved_self_sym_sizes)
        # save processed context
        processed_context: dict[str, Any] = dict()
        processed_context["dim1"] = saved_dim1
        processed_context["dim2"] = saved_dim2
        processed_context["offset"] = offset
        processed_context["input_shape"] = input_shape
        self._processed_context = processed_context

        return None

    def _input_shape(self) -> Shape:
        assert self._processed_context is not None
        input_shape: Shape = self._processed_context["input_shape"]
        return input_shape

    def _diagonal_dims(self) -> Tuple[int, int]:
        assert self._processed_context is not None
        dim1: int = self._processed_context["dim1"]
        dim2: int = self._processed_context["dim2"]
        input_shape: Shape = self._processed_context["input_shape"]
        return (
            recalibrate_dim(dim=dim1, shape=input_shape),
            recalibrate_dim(dim=dim2, shape=input_shape),
        )

    def _project_dim(self, dim: int) -> int:
        assert self._processed_context is not None
        input_shape: Shape = self._processed_context["input_shape"]
        # the diagonal is placed at the last dimension of the output
        diagonal_dims: Tuple[int, int] = self._diagonal_dims()
        batch_dims: list[int]
        batch_dims = [d for d in range(len(input_shape)) if d not in diagonal_dims]
        return batch_dims[dim]

    def _mixed_dims(self) -> Tuple[int, ...]:
        assert self._processed_context is not None
        return (len(self._shape0) - 1,)

    def _pullback(self, derivative: Tensor) -> Tensor:
        assert self._processed_context is not None
        input_shape: Shape = self._processed_context["input_shape"]
        offset: int = self._processed_context["offset"]
        dim1: int
        dim2: int
        dim1, dim2 = self._diagonal_dims()
        view: list[int] = list(input_shape)
        for d in range(len(self._shape0) - 1):
            view[self._project_dim(dim=d)] = derivative.shape[1 + d]
        new_derivative: Tensor = torch.zeros(
            size=(derivative.shape[0], *view), dtype=self._dtype, device=self._device
        )
        diagonal: Tensor = new_derivative.diagonal(
            offset=offset, dim1=(1 + dim1), dim2=(1 + dim2)
        )
        diagonal.copy_(derivative)
        return new_derivative
