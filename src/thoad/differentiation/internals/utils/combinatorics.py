# Standard Library dependencies
from typing import Tuple


def set_partitions(size: int) -> list[Tuple[Tuple[int, ...], ...]]:
    """
    Generate all the partitions of {0, ..., size - 1} into non-empty blocks.
    For example, set_partitions(2) -> [((0, 1),), ((0,), (1,))].
    """
    partitions: list[Tuple[Tuple[int, ...], ...]] = [tuple()]
    for i in range(size):
        extended: list[Tuple[Tuple[int, ...], ...]] = list()
        for blocks in partitions:
            # insert the element in each one of the blocks
            for j, block in enumerate(blocks):
                extended.append((*blocks[:j], (*block, i), *blocks[j + 1 :]))
            # or create a new block for it
            extended.append((*blocks, (i,)))
        partitions = extended
    return partitions
