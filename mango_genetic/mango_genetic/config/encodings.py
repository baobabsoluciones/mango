from functools import cached_property
from typing import Annotated, Any, Literal, Tuple, Union

import numpy as np
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator


def _array_to_list(value: Any) -> Any:
    """
    Convert an array of numpy to a list, so it can be validated.

    :param value: Value given by the user
    :type value: Any
    :return: The list, or the same value if it is not an array
    :rtype: Any
    """
    return value.tolist() if isinstance(value, (np.ndarray, np.generic)) else value


FiniteNumber = Annotated[float, Field(allow_inf_nan=False)]
RealBound = Annotated[
    Union[FiniteNumber, Tuple[FiniteNumber, ...]], BeforeValidator(_array_to_list)
]
IntegerBound = Annotated[Union[int, Tuple[int, ...]], BeforeValidator(_array_to_list)]


class Encoding(BaseModel):
    """
    Base class of the encodings, which define the values that the genes can have.

    :param length: Number of genes of each individual
    :type length: int
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: str
    length: int = Field(ge=1)

    @property
    def bounds(self) -> tuple:
        """
        Get the bounds of the genes.

        :return: Minimum and maximum value of the genes. They are None if the encoding
            does not have bounds
        :rtype: tuple
        """
        return None, None


class _BoundedEncoding(Encoding):
    """
    Base class of the encodings with bounds.

    Each bound can be one value for all the genes, or a sequence with one for each.
    """

    @model_validator(mode="after")
    def _check_bounds(self):
        """
        Check that the bounds are consistent.

        :raises ValueError: If there is a sequence without one value for each gene, or a
            minimum is greater than its maximum
        """
        for name in ("lower", "upper"):
            bound = getattr(self, name)
            if isinstance(bound, tuple) and len(bound) != self.length:
                raise ValueError(
                    f"{name} has {len(bound)} values, but it should have one value or "
                    f"length ({self.length})"
                )
        if np.any(np.greater(self.lower, self.upper)):
            raise ValueError("lower can not be greater than upper")
        return self

    @cached_property
    def bounds(self) -> tuple:
        """
        Get the bounds of the genes.

        :return: Minimum and maximum value of the genes. Each of them is a number, or a
            read-only array if it is different for each gene
        :rtype: tuple
        """
        bounds = []
        for bound in (self.lower, self.upper):
            if isinstance(bound, tuple):
                bound = np.array(bound)
                bound.setflags(write=False)
            bounds.append(bound)
        return tuple(bounds)

    def __eq__(self, other: Any) -> bool:
        """
        Compare two encodings by their parameters, without the cached arrays.

        :param other: Object to compare with
        :type other: Any
        :return: True if they have the same type and parameters
        :rtype: bool
        """
        return type(self) is type(other) and self.model_dump() == other.model_dump()

    def __hash__(self) -> int:
        """
        Get the hash of the encoding.

        :return: Hash calculated from its parameters
        :rtype: int
        """
        return hash((self.type, self.length, self.lower, self.upper))


class Real(_BoundedEncoding):
    """
    Genes with real values.

    :param length: Number of genes of each individual
    :type length: int
    :param lower: Minimum value of the genes, or one value for each gene
    :type lower: Union[float, Sequence[float]]
    :param upper: Maximum value of the genes, or one value for each gene
    :type upper: Union[float, Sequence[float]]
    """

    type: Literal["real"] = "real"
    lower: RealBound
    upper: RealBound


class Integer(_BoundedEncoding):
    """
    Genes with integer values.

    :param length: Number of genes of each individual
    :type length: int
    :param lower: Minimum value of the genes, or one value for each gene
    :type lower: Union[int, Sequence[int]]
    :param upper: Maximum value of the genes, which is included, or one for each gene
    :type upper: Union[int, Sequence[int]]
    """

    type: Literal["integer"] = "integer"
    lower: IntegerBound
    upper: IntegerBound


class Binary(_BoundedEncoding):
    """
    Genes that can be 0 or 1.

    :param length: Number of genes of each individual
    :type length: int
    :param lower: Minimum value of the genes, or one value for each gene. The genes with
        a minimum of 1 are fixed
    :type lower: Union[int, Sequence[int]]
    :param upper: Maximum value of the genes, or one value for each gene. The genes with
        a maximum of 0 are fixed
    :type upper: Union[int, Sequence[int]]
    """

    type: Literal["binary"] = "binary"
    lower: IntegerBound = 0
    upper: IntegerBound = 1

    @model_validator(mode="after")
    def _check_binary_bounds(self):
        """
        Check that the bounds are 0 or 1.

        :raises ValueError: If there is any other value
        """
        if np.any(np.less(self.lower, 0)) or np.any(np.greater(self.upper, 1)):
            raise ValueError("lower and upper can only be 0 or 1")
        return self


class Permutation(Encoding):
    """
    Genes that are the values from 0 to length - 1, without repeating any of them.

    :param length: Number of genes of each individual
    :type length: int
    """

    type: Literal["permutation"] = "permutation"
