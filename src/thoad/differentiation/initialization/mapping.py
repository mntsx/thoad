# Standard Library Dependencies
import warnings
from typing import Type, Union

# PyTorch dependencies
import torch
import torch.nn.functional as F
from torch import Tensor

# Internal dependencies
from thoad.differentiation.internals.base import ExtendedAutogradFunction

# Extended Autograd Functions
from thoad.differentiation.internals.accumulation import (
    AccumulateGradX,
)
from thoad.differentiation.internals.activation import (
    CeluXBackward0,
    EluXBackward0,
    GeluXBackward0,
    GluXBackward0,
    HardshrinkXBackward0,
    HardtanhXBackward0,
    LeakyReluXBackward0,
    LogSigmoidXBackward0,
    LogSoftmaxXBackward0,
    PreluKernelXBackward0,
    ReluXBackward0,
    RreluWithNoiseXBackward0,
    SiluXBackward0,
    SoftmaxXBackward0,
    SoftplusXBackward0,
    SoftshrinkXBackward0,
    ThresholdXBackward0,
)
from thoad.differentiation.internals.algebra import (
    LinalgDetXBackward0,
    LinalgSlogdetXBackward0,
)
from thoad.differentiation.internals.condition import (
    WhereXBackward0,
)
from thoad.differentiation.internals.contraction import (
    AddbmmXBackward0,
    AddmmXBackward0,
    AddmvXBackward0,
    AddrXBackward0,
    BaddbmmXBackward0,
    BmmXBackward0,
    DotXBackward0,
    MmXBackward0,
    MvXBackward0,
    VdotXBackward0,
)
from thoad.differentiation.internals.distance import (
    PdistXBackward0,
)
from thoad.differentiation.internals.exponentiation import (
    Exp2XBackward0,
    ExpXBackward0,
    LdexpXBackward0,
    PowXBackward0,
    PowXBackward1,
    PowXBackward2,
    SqrtXBackward0,
)
from thoad.differentiation.internals.indexation import (
    AliasXBackward0,
    CloneXBackward0,
    IndexSelectXBackward0,
    MaskedFillXBackward0,
    SelectXBackward0,
    SliceXBackward0,
)
from thoad.differentiation.internals.loss import (
    BinaryCrossEntropyWithLogitsXBackward0,
    BinaryCrossEntropyXBackward0,
    HuberLossXBackward0,
    MseLossXBackward0,
    NllLoss2DXBackward0,
    NllLossXBackward0,
    SmoothL1LossXBackward0,
)
from thoad.differentiation.internals.mathematic import (
    AbsXBackward0,
    CeilXBackward0,
    ClampXBackward0,
    ClampXBackward1,
    FmodXBackward0,
    FmodXBackward1,
    HypotXBackward0,
    LinalgVectorNormXBackward0,
    Log10XBackward0,
    Log1PXBackward0,
    Log2XBackward0,
    LogXBackward0,
    LogitXBackward0,
    MaxXBackward0,
    MaxXBackward1,
    MaximumXBackward0,
    MeanXBackward0,
    MeanXBackward1,
    MedianXBackward0,
    MedianXBackward1,
    MinXBackward0,
    MinXBackward1,
    MinimumXBackward0,
    NegXBackward0,
    NormXBackward1,
    RemainderXBackward0,
    RemainderXBackward1,
    RoundXBackward0,
    RoundXBackward1,
    SigmoidXBackward0,
    StdMeanXBackward0,
    StdXBackward0,
    TruncXBackward0,
    XlogyXBackward0,
)
from thoad.differentiation.internals.multiplication import (
    CumprodXBackward0,
    DivXBackward0,
    DivXBackward1,
    LinalgCrossXBackward0,
    MulXBackward0,
    MulXBackward1,
    ProdXBackward0,
    ProdXBackward1,
)
from thoad.differentiation.internals.refiguration import (
    DiagEmbedXBackward0,
    DiagonalXBackward0,
    ExpandXBackward0,
    FlipXBackward0,
    PermuteXBackward0,
    RepeatXBackward0,
    RollXBackward0,
    SqueezeXBackward0,
    SqueezeXBackward1,
    SqueezeXBackward2,
    TXBackward0,
    TransposeXBackward0,
    UnsafeViewXBackward0,
    UnsqueezeXBackward0,
    ViewXBackward0,
)
from thoad.differentiation.internals.summation import (
    AddXBackward0,
    AddXBackward1,
    CumsumXBackward0,
    RsubXBackward1,
    SubXBackward0,
    SumXBackward0,
    SumXBackward1,
    TraceXBackward0,
)
from thoad.differentiation.internals.trigonometry import (
    AcosXBackward0,
    AcoshXBackward0,
    AsinXBackward0,
    AsinhXBackward0,
    Atan2XBackward0,
    AtanXBackward0,
    AtanhXBackward0,
    CosXBackward0,
    CoshXBackward0,
    Deg2RadXBackward0,
    Rad2DegXBackward0,
    SinXBackward0,
    SinhXBackward0,
    TanXBackward0,
    TanhXBackward0,
)
from thoad.typing import (
    AutogradFunction,
)


def acquire_gfn_map() -> dict[Type[AutogradFunction], Type[ExtendedAutogradFunction]]:

    # Disable warnings
    old_filters = list(warnings.filters)
    warnings.filterwarnings("ignore")

    ### Typings & definitions
    aux: Tensor
    gfn: Union[None, AutogradFunction]
    next_gfn: Union[None, AutogradFunction]
    xfn_type: Type[ExtendedAutogradFunction]
    mapper: dict[Type[AutogradFunction], Type[ExtendedAutogradFunction]] = dict()

    ### Instantiate auxiliary tensors
    TA: Tensor = torch.zeros(size=(1,), requires_grad=True)
    TB: Tensor = torch.zeros(size=(1, 1), requires_grad=True)
    TC: Tensor = torch.zeros(size=(1, 1, 1), requires_grad=True)
    TD: Tensor = torch.zeros(size=(2,), requires_grad=True)
    TE: Tensor = torch.ones(size=(1, 1), requires_grad=True)
    TF: Tensor = torch.zeros(size=(3,), requires_grad=True)
    TG: Tensor = torch.zeros(size=(2, 2, 2), requires_grad=True)
    IDX: Tensor = torch.zeros(size=(1,), dtype=torch.long)

    ### ACCUMULATION
    gfn = torch.sum(TA).grad_fn
    assert gfn is not None
    next_gfn = gfn.next_functions[0][0]
    assert next_gfn is not None
    xfn_type = AccumulateGradX
    mapper[type(next_gfn)] = xfn_type

    ### CONDITION
    # torch.where, Tensor.where
    aux = torch.where(condition=(TB > 0), input=TB, other=TB)
    xfn_type = WhereXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type

    ### EXPONENTIATION
    # torch.pow, Tensor.pow (scalar exponent)
    aux = torch.pow(input=TB, exponent=2)
    xfn_type = PowXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.pow, Tensor.pow (tensor exponent)
    aux = torch.pow(input=TB, exponent=TB)
    xfn_type = PowXBackward1
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.pow (scalar base and tensor exponent)
    aux = torch.pow(2.0, exponent=TB)
    xfn_type = PowXBackward2
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.sqrt, Tensor.sqrt
    aux = torch.sqrt(input=TB)
    xfn_type = SqrtXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.exp, Tensor.exp
    aux = torch.exp(input=TB)
    xfn_type = ExpXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.exp2, torch.special.exp2, Tensor.exp2
    aux = torch.exp2(input=TA)
    xfn_type = Exp2XBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.ldexp, Tensor.ldexp
    aux = torch.ldexp(input=TA, other=TA)
    xfn_type = LdexpXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type

    ### INDEXATION
    # torch.clone, Tensor.clone
    aux = torch.clone(input=TA)
    xfn_type = CloneXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # [...], [:, :]
    aux = TB[...]
    xfn_type = AliasXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # [int], torch.select, Tensor.select
    aux = torch.select(input=TA, dim=0, index=0)
    xfn_type = SelectXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # [:]
    aux = TA[:]
    xfn_type = SliceXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # # [Tensor]
    # aux = TA[TA > 0]
    # xfn_type = IndexXBackward0
    # mapper[type(aux.grad_fn)] = xfn_type
    # torch.index_select, Tensor.index_select
    aux = torch.index_select(input=TA, dim=0, index=IDX)
    xfn_type = IndexSelectXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # # torch.index_put, Tensor.index_put_
    # aux = torch.index_put(input=TA, indices=(IDX,), values=TA)
    # xfn_type = IndexPutXBackward0
    # mapper[type(aux.grad_fn)] = xfn_type
    # # torch.masked_select, Tensor.masked_select
    # aux = torch.masked_select(input=TA, mask=(TA >= 0.0))
    # xfn_type = MaskedSelectXBackward0
    # mapper[type(aux.grad_fn)] = xfn_type
    # # torch.masked_scatter, Tensor.masked_scatter
    # aux = torch.masked_scatter(input=TA, mask=(TA >= 0.0), source=TA)
    # xfn_type = MaskedScatterXBackward0
    # mapper[type(aux.grad_fn)] = xfn_type
    # # torch.gather, Tensor.gather
    # aux = torch.gather(input=TA, dim=0, index=IDX)
    # xfn_type = GatherXBackward0
    # mapper[type(aux.grad_fn)] = xfn_type
    # # torch.scatter, Tensor.scatter_
    # aux = torch.scatter(input=TA, dim=0, index=TA.long(), src=TA)
    # xfn_type = ScatterXBackward0
    # mapper[type(aux.grad_fn)] = xfn_type
    # # torch.take, Tensor.take
    # aux = torch.take(input=TA, index=TA.long())
    # xfn_type = TakeXBackward0
    # mapper[type(aux.grad_fn)] = xfn_type
    # # torch.put, Tensor.put
    # aux = torch.put(input=TA, index=TA.long(), source=TA)
    # xfn_type = PutXBackward0
    # mapper[type(aux.grad_fn)] = xfn_type
    # torch.masked_fill, Tensor.masked_fill (scalar value)
    aux = torch.masked_fill(input=TA, mask=(TA > 0), value=0.0)
    xfn_type = MaskedFillXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type

    ### LOSS
    # torch.nn.MSELoss, torch.nn.functional.mse_loss
    aux = torch.nn.functional.mse_loss(input=TA, target=TA)
    xfn_type = MseLossXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.nn.SmoothL1Loss, torch.nn.functional.smooth_l1_loss
    aux = torch.nn.functional.smooth_l1_loss(input=TA, target=TA)
    xfn_type = SmoothL1LossXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.nn.BCELoss, torch.nn.functional.binary_cross_entropy
    aux = torch.nn.functional.binary_cross_entropy(input=TA, target=TA)
    xfn_type = BinaryCrossEntropyXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.nn.BCEWithLogitsLoss, torch.nn.functional.binary_cross_entropy_with_logits
    aux = torch.nn.functional.binary_cross_entropy_with_logits(input=TA, target=TA)
    xfn_type = BinaryCrossEntropyWithLogitsXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.nn.HuberLoss, torch.nn.functional.huber_loss
    aux = torch.nn.functional.huber_loss(input=TA, target=TA)
    xfn_type = HuberLossXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.nn.NLLLoss, torch.nn.functional.nll_loss, torch.nn.functional.cross_entropy
    aux = torch.nn.functional.nll_loss(input=TB, target=IDX)
    xfn_type = NllLossXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # (2 or more spatial dimensions)
    aux = torch.nn.functional.nll_loss(
        input=TC.unsqueeze(dim=0), target=IDX.view(size=(1, 1, 1))
    )
    xfn_type = NllLoss2DXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type

    ### LINEAR UNITS
    # torch.nn.CeLU, torch.nn.functional.celu
    aux = torch.nn.functional.celu(input=TA)
    xfn_type = CeluXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.nn.ELU, torch.nn.functional.elu, torch.nn.SELU, torch.nn.functional.selu
    aux = torch.nn.functional.elu(input=TA)
    xfn_type = EluXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.nn.GeLU, torch.nn.functional.gelu
    aux = torch.nn.functional.gelu(input=TA)
    xfn_type = GeluXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.nn.GLU, torch.nn.functional.glu
    aux = torch.nn.functional.glu(input=TD)
    xfn_type = GluXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.nn.LeakyReLU, torch.nn.functional.leaky_relu
    aux = torch.nn.functional.leaky_relu(input=TA)
    xfn_type = LeakyReluXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.nn.PReLU, torch.nn.functional.prelu
    aux = torch.nn.functional.prelu(input=TA, weight=TA)
    xfn_type = PreluKernelXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.relu, torch.nn.ReLU, torch.nn.functional.relu
    aux = torch.nn.functional.relu(input=TA)
    xfn_type = ReluXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.nn.RReLU, torch.nn.functional.rrelu
    aux = torch.nn.functional.rrelu(input=TA)
    xfn_type = RreluWithNoiseXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.nn.SiLU, torch.nn.functional.silu
    aux = torch.nn.functional.silu(input=TA)
    xfn_type = SiluXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.nn.Hardtanh, torch.nn.functional.hardtanh
    aux = torch.nn.functional.hardtanh(input=TA)
    xfn_type = HardtanhXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.nn.Hardshrink, torch.nn.functional.hardshrink
    aux = torch.nn.functional.hardshrink(input=TA)
    xfn_type = HardshrinkXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.nn.Softshrink, torch.nn.functional.softshrink
    aux = torch.nn.functional.softshrink(input=TA)
    xfn_type = SoftshrinkXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.nn.Threshold, torch.nn.functional.threshold
    aux = torch.nn.functional.threshold(input=TA, threshold=0.0, value=0.0)
    xfn_type = ThresholdXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type

    ### MATRIX MULTIPLICATION
    # torch.addmm, torch.nn.Linear, torch.nn.functional.linear
    aux = torch.addmm(input=TB, mat1=TB, mat2=TB)
    xfn_type = AddmmXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.bmm, Tensor.bmm
    aux = torch.bmm(input=TC, mat2=TC)
    xfn_type = BmmXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # @, torch.dot, Tensor.dot
    aux = torch.dot(input=TA, tensor=TA)
    xfn_type = DotXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # @, torch.mm, torch.matmul, torch.nn.Linear, torch.nn.functional.linear
    aux = torch.mm(input=TB, mat2=TB)
    xfn_type = MmXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # @, torch.mv
    aux = torch.mv(input=TB, vec=TA)
    xfn_type = MvXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.addbmm, Tensor.addbmm
    aux = torch.addbmm(input=TB, batch1=TC, batch2=TC)
    xfn_type = AddbmmXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.addmv, Tensor.addmv
    aux = torch.addmv(input=TA, mat=TB, vec=TA)
    xfn_type = AddmvXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.addr, Tensor.addr
    aux = torch.addr(input=TB, vec1=TA, vec2=TA)
    xfn_type = AddrXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.baddbmm, Tensor.baddbmm
    aux = torch.baddbmm(input=TC, batch1=TC, batch2=TC)
    xfn_type = BaddbmmXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.vdot, Tensor.vdot
    aux = torch.vdot(TA, TA)
    xfn_type = VdotXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type

    ### LINEAR ALGEBRA
    # torch.det, torch.linalg.det, Tensor.det
    aux = torch.linalg.det(TB)
    xfn_type = LinalgDetXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.slogdet, torch.logdet, torch.linalg.slogdet
    aux = torch.linalg.slogdet(TE)[1]
    xfn_type = LinalgSlogdetXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type

    ### PRODUCTS
    # /, torch.div, Tensor.div, Tensor.div_
    aux = torch.div(input=TB, other=TB)
    xfn_type = DivXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # *, torch.mul, torch.multiply, Tensor.mul, Tensor.mul_
    aux = torch.mul(input=TB, other=TB)
    xfn_type = MulXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.prod, Tensor.prod (all dims)
    aux = torch.prod(input=TB)
    xfn_type = ProdXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.prod, Tensor.prod (along dim=1)
    aux = torch.prod(input=TB, dim=1)
    xfn_type = ProdXBackward1
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.cross, torch.linalg.cross, Tensor.cross
    aux = torch.linalg.cross(input=TF, other=TF)
    xfn_type = LinalgCrossXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.cumprod, Tensor.cumprod
    aux = torch.cumprod(input=TA, dim=0)
    xfn_type = CumprodXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # division by a number (operations composed by PyTorch)
    aux = torch.nn.functional.cross_entropy(input=TB, target=TB)
    xfn_type = DivXBackward1
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type

    ### RESHAPE
    # torch.expand, Tensor.expand, Tensor.expand_as
    aux = TA.expand(size=(1,))
    xfn_type = ExpandXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.permute, Tensor.permute, Tensor.T
    aux = torch.permute(input=TB, dims=(0, 1))
    xfn_type = PermuteXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.view, Tensor.view, Tensor.view_as ~ torch.reshape, Tensor.reshape
    aux = TA.view(size=(1, 1))
    xfn_type = ViewXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.repeat, Tensor.repeat
    aux = TA.repeat(repeats=(1,))
    xfn_type = RepeatXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.squeeze, Tensor.squeeze (no dim)
    aux = TC.squeeze()
    xfn_type = SqueezeXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.squeeze, Tensor.squeeze (dim=0)
    aux = TC.squeeze(dim=0)
    xfn_type = SqueezeXBackward1
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.squeeze, Tensor.squeeze (dims=(0,1))
    aux = TC.squeeze(dim=(0, 1))
    xfn_type = SqueezeXBackward2
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.t, Tensor.t
    aux = torch.t(input=TB)
    xfn_type = TXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.transpose, Tensor.transpose
    aux = torch.transpose(input=TB, dim0=0, dim1=1)
    xfn_type = TransposeXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.unsqueeze, Tensor.unsqueeze
    aux = TA.unsqueeze(dim=0)
    xfn_type = UnsqueezeXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.diag_embed, torch.diag (vector)
    aux = torch.diag_embed(input=TA)
    xfn_type = DiagEmbedXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.diagonal, Tensor.diagonal
    aux = torch.diagonal(input=TB)
    xfn_type = DiagonalXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.diag (matrix)
    aux = torch.diag(input=TB)
    xfn_type = DiagonalXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.flip, Tensor.flip
    aux = torch.flip(input=TA, dims=(0,))
    xfn_type = FlipXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.roll, Tensor.roll
    aux = torch.roll(input=TA, shifts=1)
    xfn_type = RollXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.reshape, Tensor.reshape (non-contiguous tensors)
    aux = torch.permute(TG, dims=(2, 0, 1)).reshape(shape=(2, 4))
    xfn_type = ViewXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type

    ### SOFTENING
    # torch.softmax, torch.nn.Softmax, torch.nn.functional.softmax
    aux = torch.nn.functional.softmax(input=TA, dim=0)
    xfn_type = SoftmaxXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.nn.functional.scaled_dot_product_attention (masked rows are zeroed)
    if hasattr(torch, "_safe_softmax"):
        aux = getattr(torch, "_safe_softmax")(TA, dim=0)
        xfn_type = SoftmaxXBackward0
        gfn = aux.grad_fn
        assert gfn is not None
        mapper[type(gfn)] = xfn_type
    # torch.nn.LogSoftmax, torch.nn.functional.log_softmax
    aux = torch.nn.functional.log_softmax(input=TA, dim=0)
    xfn_type = LogSoftmaxXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.nn.Softplus, torch.nn.functional.softplus
    aux = torch.nn.functional.softplus(input=TA)
    xfn_type = SoftplusXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.nn.LogSigmoid, torch.nn.functional.logsigmoid
    aux = torch.nn.functional.logsigmoid(input=TA)
    xfn_type = LogSigmoidXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type

    ### SUMMATIONS
    # +, torch.add, Tensor.add
    aux = torch.add(input=TB, other=TB)
    xfn_type = AddXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.sub, Tensor.subtract
    aux = torch.sub(input=TB, other=TB)
    xfn_type = SubXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.rsub, [number] - [Tensor]
    aux = torch.rsub(TA, 1.0)
    xfn_type = RsubXBackward1
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.sum, Tensor.sum (all dims)
    aux = torch.sum(input=TB)
    xfn_type = SumXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.sum, Tensor.sum (dim=(1,))
    aux = torch.sum(input=TB, dim=(1,))
    xfn_type = SumXBackward1
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.cumsum, Tensor.cumsum
    aux = torch.cumsum(input=TA, dim=0)
    xfn_type = CumsumXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.trace, Tensor.trace
    aux = torch.trace(input=TB)
    xfn_type = TraceXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type

    ### TRIGONOMETRY
    # torch.sin
    aux = torch.sin(input=TB)
    xfn_type = SinXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.cos
    aux = torch.cos(input=TB)
    xfn_type = CosXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.tan
    aux = torch.tan(input=TB)
    xfn_type = TanXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.sinh
    aux = torch.sinh(input=TB)
    xfn_type = SinhXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.cosh
    aux = torch.cosh(input=TB)
    xfn_type = CoshXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.tanh
    aux = torch.tanh(input=TB)
    xfn_type = TanhXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.acos, torch.arccos, Tensor.acos
    aux = torch.acos(input=TA)
    xfn_type = AcosXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.acosh, torch.arccosh, Tensor.acosh
    aux = torch.acosh(input=(TA + 2))
    xfn_type = AcoshXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.asin, torch.arcsin, Tensor.asin
    aux = torch.asin(input=TA)
    xfn_type = AsinXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.asinh, torch.arcsinh, Tensor.asinh
    aux = torch.asinh(input=TA)
    xfn_type = AsinhXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.atan, torch.arctan, Tensor.atan
    aux = torch.atan(input=TA)
    xfn_type = AtanXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.atanh, torch.arctanh, Tensor.atanh
    aux = torch.atanh(input=TA)
    xfn_type = AtanhXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.atan2, torch.arctan2, Tensor.atan2
    aux = torch.atan2(input=TA, other=TA)
    xfn_type = Atan2XBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.deg2rad, Tensor.deg2rad
    aux = torch.deg2rad(input=TA)
    xfn_type = Deg2RadXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.rad2deg, Tensor.rad2deg
    aux = torch.rad2deg(input=TA)
    xfn_type = Rad2DegXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type

    ### MORE MATH
    # torch.abs
    aux = torch.abs(input=TB)
    xfn_type = AbsXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.log
    aux = torch.log(input=TB)
    xfn_type = LogXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.log2
    aux = torch.log2(input=TB)
    xfn_type = Log2XBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.log10
    aux = torch.log10(input=TB)
    xfn_type = Log10XBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.max (dim=1)
    aux = torch.max(input=TB, dim=1)[0]
    xfn_type = MaxXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.max (all dims)
    aux = torch.max(input=TB)
    xfn_type = MaxXBackward1
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.maximum (dim=1)
    aux = torch.maximum(input=TB, other=TB)
    xfn_type = MaximumXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.mean (all dims)
    aux = torch.mean(input=TB)
    xfn_type = MeanXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.mean (dim=1)
    aux = torch.mean(input=TB, dim=1)
    xfn_type = MeanXBackward1
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.min (dim=1)
    aux = torch.min(input=TB, dim=1)[0]
    xfn_type = MinXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.min (all dims)
    aux = torch.min(input=TB)
    xfn_type = MinXBackward1
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.minimum (dim=1)
    aux = torch.minimum(input=TB, other=TB)
    xfn_type = MinimumXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.neg
    aux = torch.neg(input=TB)
    xfn_type = NegXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.sigmoid, torch.nn.Sigmoid, torch.nn.functional.sigmoid
    aux = torch.nn.functional.sigmoid(input=TA)
    xfn_type = SigmoidXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.special.xlogy
    aux = torch.special.xlogy(input=TB, other=TB)
    xfn_type = XlogyXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.ceil, Tensor.ceil
    aux = torch.ceil(input=TA)
    xfn_type = CeilXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.clamp, torch.clip, Tensor.clamp (tensor limits)
    aux = torch.clamp(input=TA, min=TA, max=TA)
    xfn_type = ClampXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.clamp, torch.clip, Tensor.clamp (scalar limits)
    aux = torch.clamp(input=TA, min=0.0, max=1.0)
    xfn_type = ClampXBackward1
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.fmod, Tensor.fmod (scalar divisor)
    aux = torch.fmod(input=TA, other=1.0)
    xfn_type = FmodXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.fmod, Tensor.fmod (tensor divisor)
    aux = torch.fmod(input=TA, other=TA)
    xfn_type = FmodXBackward1
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.hypot, Tensor.hypot
    aux = torch.hypot(input=TA, other=TA)
    xfn_type = HypotXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.log1p, torch.special.log1p, Tensor.log1p
    aux = torch.log1p(input=TA)
    xfn_type = Log1PXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.logit, torch.special.logit, Tensor.logit
    aux = torch.logit(input=TA)
    xfn_type = LogitXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.median, Tensor.median (no dim)
    aux = torch.median(input=TA)
    xfn_type = MedianXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.median, Tensor.median (dim)
    aux = torch.median(input=TA, dim=0)[0]
    xfn_type = MedianXBackward1
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.norm, torch.linalg.norm, torch.linalg.vector_norm, Tensor.norm
    aux = torch.linalg.vector_norm(TA)
    xfn_type = LinalgVectorNormXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.nn.functional.pairwise_distance (norm of the differences and stabilizing sum)
    aux = torch.pairwise_distance(TB, TB)
    xfn_type = NormXBackward1
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    next_gfn = gfn.next_functions[0][0]
    assert next_gfn is not None
    xfn_type = AddXBackward1
    mapper[type(next_gfn)] = xfn_type
    # torch.remainder, Tensor.remainder (scalar divisor)
    aux = torch.remainder(TA, 1.0)
    xfn_type = RemainderXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.remainder, Tensor.remainder (tensor divisor)
    aux = torch.remainder(TA, TA)
    xfn_type = RemainderXBackward1
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.round, Tensor.round
    aux = torch.round(input=TA)
    xfn_type = RoundXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.round, Tensor.round (decimals)
    aux = torch.round(input=TA, decimals=1)
    xfn_type = RoundXBackward1
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.std, Tensor.std
    aux = torch.std(input=TA)
    xfn_type = StdXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.std_mean
    aux = torch.std_mean(input=TA)[0]
    xfn_type = StdMeanXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type
    # torch.trunc, torch.fix, Tensor.trunc
    aux = torch.trunc(input=TA)
    xfn_type = TruncXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type

    ### DISTANCES
    # torch.pdist, torch.nn.functional.pdist
    aux = torch.pdist(input=TB)
    xfn_type = PdistXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type

    ### EXTRA
    # ...
    aux = F.scaled_dot_product_attention(query=TB, key=TB.T, value=TB.T)
    gfn = aux.grad_fn
    assert gfn is not None
    next_gfn = gfn
    for _ in range(3):
        next_gfn = next_gfn.next_functions[0][0]
        assert next_gfn is not None
    xfn_type = MulXBackward1
    mapper[type(next_gfn)] = xfn_type
    # ...
    aux = TC @ TC
    xfn_type = UnsafeViewXBackward0
    gfn = aux.grad_fn
    assert gfn is not None
    mapper[type(gfn)] = xfn_type

    # gc.collect()

    # Reenable warnings
    warnings.filters = old_filters

    return mapper
