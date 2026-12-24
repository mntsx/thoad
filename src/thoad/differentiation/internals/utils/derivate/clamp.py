# Standard Library dependencies
from typing import Sequence, Union

# Pytorch dependencies
import torch
from torch import Tensor


def clamp_derivate(tensors: Sequence[Union[None, float, Tensor]], index: int) -> Tensor:
    """
    First derivative of clamp(input, min, max) with respect to the argument in position
    `index` (superior orders are null).

    The derivative at the limits depends on the version of PyTorch, so it is obtained
    from the function itself in order to follow the same criterion.
    """
    with torch.enable_grad():
        inputs: list[Union[None, float, Tensor]] = list(tensors)
        limits: list[Tensor] = [T for T in inputs if isinstance(T, Tensor)]
        shape: torch.Size = torch.broadcast_shapes(*(T.shape for T in limits))
        variable: Union[None, float, Tensor] = inputs[index]
        assert isinstance(variable, Tensor)
        # expand the variable to obtain one derivative for each output element
        variable = variable.detach().broadcast_to(size=shape).clone().requires_grad_()
        inputs[index] = variable
        output: Tensor = torch.clamp(inputs[0], min=inputs[1], max=inputs[2])
        (derivative,) = torch.autograd.grad(outputs=output.sum(), inputs=variable)
    return derivative
