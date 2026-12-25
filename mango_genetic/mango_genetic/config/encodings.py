from functools import cached_property
from typing import Annotated, Any, Dict, Literal, Tuple, Union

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
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: str

    @property
    def bounds(self) -> tuple:
        """
        Get the bounds of the genes.

        :return: Minimum and maximum value of the genes. They are None if the encoding
            does not have bounds
        :rtype: tuple
        """
        return None, None

    def decode(self, genes: np.ndarray) -> Any:
        """
        Convert genes to the values that they represent.

        :param genes: Genes of one solution, or matrix with one solution in each row
        :type genes: numpy.ndarray
        :return: The values
        :rtype: Any
        """
        return np.array(genes)

    def encode(self, values: Any) -> np.ndarray:
        """
        Convert values to the genes that represent them. It is the opposite of decode.

        :param values: Values of one solution
        :type values: Any
        :return: Genes of the solution
        :rtype: numpy.ndarray
        """
        return np.array(values)


class _BoundedEncoding(Encoding):
    """
    Base class of the encodings with bounds.

    Each bound can be one value for all the genes, or a sequence with one for each.
    """

    length: int = Field(ge=1)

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
    length: int = Field(ge=1)


class Categorical(Encoding):
    """
    Genes that can have one of several options without any order.

    The genes are the positions of the options, starting from 0. Use ``decode`` to get
    the options.

    :param length: Number of genes of each individual
    :type length: int
    :param options: Values that each gene can have, at least two
    :type options: Sequence[Union[str, int, float, bool]]

    Example:
        >>> encoding = Categorical(length=3, options=["car", "train", "plane"])
        >>> encoding.decode([0, 2, 2])
        array(['car', 'plane', 'plane'], dtype='<U5')
    """

    type: Literal["categorical"] = "categorical"
    length: int = Field(ge=1)
    options: Annotated[
        Tuple[Union[bool, int, float, str], ...],
        BeforeValidator(
            lambda value: (
                list(value) if isinstance(value, range) else _array_to_list(value)
            )
        ),
    ] = Field(min_length=2)

    @model_validator(mode="after")
    def _check_options(self):
        """
        Check that the options are different.

        :raises ValueError: If any of them is repeated
        """
        if len(set(self.options)) < len(self.options):
            raise ValueError("options can not have repeated values")
        return self

    @property
    def bounds(self) -> tuple:
        """
        Get the bounds of the genes.

        :return: First and last position of the options
        :rtype: tuple
        """
        return 0, len(self.options) - 1

    def decode(self, genes: np.ndarray) -> np.ndarray:
        """
        Convert genes to the options that they represent.

        :param genes: Genes of one solution, or matrix with one solution in each row
        :type genes: numpy.ndarray
        :return: Option of each gene
        :rtype: numpy.ndarray
        """
        is_same_type = len({type(option) for option in self.options}) == 1
        options = np.array(self.options, dtype=None if is_same_type else object)
        return options[np.asarray(genes, dtype=int)]

    def encode(self, values: Any) -> np.ndarray:
        """
        Convert options to the genes that represent them.

        :param values: Option of each gene
        :type values: Sequence
        :return: Position of each option
        :rtype: numpy.ndarray
        :raises ValueError: If any value is not one of the options
        """
        return np.array([self.options.index(value) for value in values], dtype=int)


AnyPart = Annotated[
    Union[Real, Integer, Binary, Categorical], Field(discriminator="type")
]


class Mixed(Encoding):
    """
    Genes of different types.

    The genes of all the parts are together in one array of real numbers, in the same
    order. Use ``decode`` to get the values of each part.

    :param parts: Name and encoding of each part. All the encodings are valid except
        ``Permutation`` and ``Mixed``
    :type parts: Dict[str, Encoding]

    Example:
        >>> encoding = Mixed(
        ...     parts={
        ...         "price": Real(length=2, lower=0, upper=10),
        ...         "shop": Categorical(length=1, options=["Madrid", "Paris"]),
        ...     }
        ... )
        >>> encoding.decode([2.5, 7, 1])
        {'price': array([2.5, 7. ]), 'shop': array(['Paris'], dtype='<U6')}
    """

    type: Literal["mixed"] = "mixed"
    parts: Dict[str, AnyPart] = Field(min_length=1)

    @property
    def length(self) -> int:
        """
        Get the number of genes of each individual.

        :return: Sum of the genes of all the parts
        :rtype: int
        """
        return len(self.types)

    @cached_property
    def types(self) -> Tuple[str, ...]:
        """
        Get the type of each gene.

        :return: Name of the encoding of each gene
        :rtype: Tuple[str, ...]
        """
        return tuple(
            part.type for part in self.parts.values() for _ in range(part.length)
        )

    @cached_property
    def is_real(self) -> np.ndarray:
        """
        Get which genes are real numbers. The others can only have some values.

        :return: Array with one value for each gene
        :rtype: numpy.ndarray
        """
        return np.array(self.types) == "real"

    @cached_property
    def bounds(self) -> tuple:
        """
        Get the bounds of the genes.

        :return: Read-only arrays with the minimum and the maximum value of each gene
        :rtype: tuple
        """
        bounds = []
        for position in range(2):
            bound = np.concatenate(
                [
                    np.broadcast_to(part.bounds[position], part.length)
                    for part in self.parts.values()
                ]
            ).astype(float)
            bound.setflags(write=False)
            bounds.append(bound)
        return tuple(bounds)

    def decode(self, genes: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Convert genes to the values of each part.

        :param genes: Genes of one solution, or matrix with one solution in each row
        :type genes: numpy.ndarray
        :return: Values of each part. They are integers in the integer and binary parts,
            and options in the categorical ones
        :rtype: Dict[str, numpy.ndarray]
        """
        genes = np.asarray(genes)
        values = {}
        start = 0
        for name, part in self.parts.items():
            own = genes[..., start : start + part.length]
            if part.type in ("integer", "binary"):
                own = own.astype(int)
            values[name] = part.decode(own)
            start += part.length
        return values

    def encode(self, values: Dict[str, Any]) -> np.ndarray:
        """
        Convert the values of each part to the genes that represent them.

        :param values: Values of each part
        :type values: Dict[str, Any]
        :return: Genes of the solution
        :rtype: numpy.ndarray
        :raises ValueError: If the names or the number of values are not the ones of the
            parts
        """
        if set(values) != set(self.parts):
            raise ValueError(
                f"The parts should be {list(self.parts)}, but they are {list(values)}"
            )
        genes = []
        for name, part in self.parts.items():
            own = part.encode(values[name])
            if own.shape != (part.length,):
                raise ValueError(
                    f"{name} should have {part.length} values, but its shape is "
                    f"{own.shape}"
                )
            genes.append(own)
        return np.concatenate(genes).astype(float)

    def __eq__(self, other: Any) -> bool:
        """
        Compare two encodings by their parts, without the cached arrays.

        :param other: Object to compare with
        :type other: Any
        :return: True if they have the same parts in the same order
        :rtype: bool
        """
        return type(self) is type(other) and (
            list(self.parts.items()) == list(other.parts.items())
        )

    def __hash__(self) -> int:
        """
        Get the hash of the encoding.

        :return: Hash calculated from its parts
        :rtype: int
        """
        return hash(tuple(self.parts.items()))
