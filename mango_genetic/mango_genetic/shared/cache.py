import pickle
from hashlib import blake2b
from typing import Any, Optional

import numpy as np

KEY_SIZE = 16


class FitnessCache:
    """
    Results of the last solutions evaluated, to not evaluate the same one twice.

    The genes are not stored, only a digest of them, so the memory does not depend on
    the number of genes. When it is full, the solutions that have not been used for the
    longest time are forgotten.

    :param size: Maximum number of solutions. With 0 nothing is remembered
    :type size: int
    """

    def __init__(self, size: int):
        self._size = size
        self._unpacked = {}
        self._packed = None

    @property
    def _results(self) -> dict:
        """
        Get the results, unpacking them if needed.

        :return: Result of each key
        :rtype: dict
        """
        if self._packed is not None:
            self._unpacked = pickle.loads(self._packed)
            self._packed = None
        return self._unpacked

    def pack(self) -> bytes:
        """
        Get all the results as bytes, to send them to another process.

        :return: The results, which can be used with unpack
        :rtype: bytes
        """
        if self._packed is not None:
            return self._packed
        return pickle.dumps(self._unpacked, pickle.HIGHEST_PROTOCOL)

    def unpack(self, packed: bytes):
        """
        Replace all the results with the ones of another process.

        The bytes are not read until a result is needed, so a process that only sends
        them to another one does not waste time.

        :param packed: Result of pack
        :type packed: bytes
        """
        self._packed = packed

    def __len__(self) -> int:
        return len(self._results)

    @staticmethod
    def get_key(genes: np.ndarray) -> bytes:
        """
        Get the key that identifies a solution.

        :param genes: Genes of the solution
        :type genes: numpy.ndarray
        :return: Digest of the genes
        :rtype: bytes
        """
        return blake2b(genes.tobytes(), digest_size=KEY_SIZE).digest()

    def get(self, key: bytes) -> Optional[Any]:
        """
        Get the result of a solution.

        :param key: Key of the solution
        :type key: bytes
        :return: The result, or None if it is not known
        :rtype: Optional[Any]
        """
        result = self._results.pop(key, None)
        if result is not None:
            self._results[key] = result
        return result

    def add(self, key: bytes, result: Any):
        """
        Remember the result of a solution.

        :param key: Key of the solution
        :type key: bytes
        :param result: Result of the evaluation
        :type result: Any
        """
        if self._size == 0:
            return
        self._results.pop(key, None)
        self._results[key] = result
        if len(self._results) > self._size:
            del self._results[next(iter(self._results))]

    def clear(self):
        """
        Forget all the solutions.
        """
        self._packed = None
        self._unpacked = {}

    def items(self) -> list:
        """
        Get all the solutions, starting from the first one that would be forgotten.

        :return: Tuples with the key and the result
        :rtype: list
        """
        return list(self._results.items())
