# Internal dependencies
from thoad.differentiation.internals.indexation.clone import CloneXBackward0


class AliasXBackward0(CloneXBackward0):
    """
    PyTorch records AliasBackward0 when indexing with [...] or [:, :]. As a clone, its
    derivative is the identity.
    """
