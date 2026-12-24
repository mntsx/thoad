import operator
from typing import Any, Sequence, SupportsIndex


def recalibrate_dim(dim: SupportsIndex, shape: Sequence[Any]) -> int:
    """
    Normalize `dim` to a valid non-negative axis in [0, len(shape)),
    accepting Python ints, NumPy ints, PyTorch ints, and unsigned encodings
    of negatives coming from C/C++ (e.g., 2**64-1 for -1).
    """
    d: int = operator.index(dim)  # robust int extraction
    n: int = len(shape)

    # Fast paths: already valid, or normal Python negative
    if 0 <= d < n:
        return d
    if d < 0:
        d += n
        if 0 <= d < n:
            return d

    # Heuristic: decode common unsigned encodings (uint64 then uint32)
    for bits in (64, 32):
        base: int = 1 << bits
        max_pos: int = (base >> 1) - 1  # largest signed positive
        if max_pos < d <= base - 1:
            d = d - base  # reinterpret as signed (negative)
            break

    # Re-check after decoding two's complement
    if d < 0:
        d += n
    if 0 <= d < n:
        return d

    raise IndexError(f"dim {d} out of range for rank {n}")


def decode_signed(value: SupportsIndex) -> int:
    """
    Decode the unsigned (uint64) encoding that PyTorch uses to expose some negative
    integers.
    """
    decoded: int = operator.index(value)
    if (1 << 63) <= decoded < (1 << 64):
        decoded -= 1 << 64
    return decoded


def recalibrate_index(index: int, dim_size: int) -> int:
    """
    Normalize `index` to [0, dim_size), decoding the unsigned encodings that PyTorch
    uses to store negative indices.
    """
    idx: int = operator.index(index)
    for bits in (64, 32):
        base: int = 1 << bits
        if (base >> 1) <= idx < base:
            idx -= base  # reinterpret as signed (negative)
            break
    if idx < 0:
        idx += dim_size
    if not 0 <= idx < max(1, dim_size):
        raise IndexError(f"index {index} out of range for size {dim_size}")
    return idx
