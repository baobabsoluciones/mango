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

    def get_state(self) -> Optional[dict]:
        """
        Get the state of the generators, to continue later with the same numbers.

        :return: State that can be converted to JSON, or None if the generators are the
            global ones
        :rtype: Optional[dict]
        """
        if self.python is random:
            return None
        python = self.python.getstate()
        name, keys, *numpy = self.numpy.get_state()
        return {
            "python": [python[0], list(python[1]), python[2]],
            "numpy": [name, keys.tolist(), *numpy],
        }

    def set_state(self, state: Optional[dict]):
        """
        Continue from a previous state.

        The global generators are never changed.

        :param state: Result of get_state
        :type state: dict, optional
        """
        if state is None or self.python is random:
            return
        version, keys, gauss = state["python"]
        self.python.setstate((version, tuple(keys), gauss))
        self.numpy.set_state(tuple(state["numpy"]))
