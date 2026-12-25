import random
from typing import Optional

import numpy as np


class RandomSource:
    """
    Random number generators used by a genetic algorithm.

    With a seed, the generators are private to this object, so the results can be
    reproduced and do not depend on other code that uses random numbers. Without a
    seed, the global generators of ``random`` and ``numpy.random`` are used.

    :param seed: Seed for the generators
    :type seed: int, optional
    """

    def __init__(self, seed: Optional[int] = None):
        if seed is None:
            self.python = random
            self.numpy = np.random
        else:
            self.python = random.Random(seed)
            self.numpy = np.random.RandomState(seed)
