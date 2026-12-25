from pathlib import Path
from typing import Callable, ClassVar, FrozenSet, Literal, Optional, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator

ALL_ENCODINGS = frozenset(
    ["real", "integer", "binary", "permutation", "categorical", "mixed"]
)
ONLY_REAL = frozenset(["real"])
REAL_OR_MIXED = frozenset(["real", "mixed"])
ONLY_PERMUTATION = frozenset(["permutation"])


def _check_different(value: Tuple[str, ...]) -> Tuple[str, ...]:
    """
    Check that there are no repeated names.

    :param value: Names given by the user
    :type value: Tuple[str, ...]
    :return: The same names
    :rtype: Tuple[str, ...]
    :raises ValueError: If any of them is repeated
    """
    if len(set(value)) < len(value):
        raise ValueError("operators can not have repeated names")
    return value


class Operator(BaseModel):
    """
    Base class of the operators, which have their own parameters.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    encodings: ClassVar[FrozenSet[str]] = ALL_ENCODINGS
    min_length: ClassVar[int] = 1

    type: str


# -------------------
# Algorithm
# -------------------
class LSHADE(BaseModel):
    """
    Differential evolution that adapts its parameters and reduces its population.

    It is only for real genes, and it replaces the selection, the crossover, the mutation
    and the replacement. The size of the population decreases from ``population_size`` to
    ``final_population_size`` at the end of the run.

    :param final_population_size: Number of individuals at the end
    :type final_population_size: int
    :param best_share: Share of the population from which a good individual is chosen to
        guide each change. With a lower value it converges sooner
    :type best_share: float
    :param memory_size: Number of generations whose best parameters are remembered
    :type memory_size: int
    :param archive_rate: Number of replaced individuals that are remembered, relative to
        the size of the population
    :type archive_rate: float
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["l-shade"] = "l-shade"
    final_population_size: int = Field(4, ge=4)
    best_share: float = Field(0.11, gt=0, le=1)
    memory_size: int = Field(6, ge=1)
    archive_rate: float = Field(2.6, ge=0)


# -------------------
# Selection
# -------------------
class Selection(Operator):
    """
    Base class of the methods to select the parents.
    """

    several_objectives: ClassVar[bool] = True


class RandomSelection(Selection):
    """
    All the individuals have the same probability.
    """

    type: Literal["random"] = "random"


class Elitism(Selection):
    """
    Only the best individuals can be selected, with the same probability.

    :param size: Number of individuals that can be selected
    :type size: int
    """

    type: Literal["elitism"] = "elitism"
    size: int = Field(20, ge=1)


class Rank(Selection):
    """
    The probability decreases linearly from the best individual to the worst one.

    :param pressure: Expected number of times that the best individual is selected, if
        as many parents as individuals were selected. It goes from 1 to 2
    :type pressure: float
    """

    type: Literal["rank"] = "rank"
    pressure: float = Field(2.0, ge=1, le=2)


class Order(Selection):
    """
    The probability is proportional to the position, starting from the worst individual.
    """

    type: Literal["order"] = "order"


class Roulette(Selection):
    """
    The probability is proportional to the distance to the worst fitness.
    """

    several_objectives: ClassVar[bool] = False

    type: Literal["roulette"] = "roulette"


class Tournament(Selection):
    """
    The best of several individuals chosen at random is selected.

    :param size: Number of individuals of each tournament
    :type size: int
    """

    type: Literal["tournament"] = "tournament"
    size: int = Field(2, ge=1)


# -------------------
# Crossover
# -------------------
class _NotPermutationCrossover(Operator):
    """
    Base class of the crossovers that do not work with permutations.
    """

    encodings: ClassVar[FrozenSet[str]] = ALL_ENCODINGS - ONLY_PERMUTATION


class OneSplit(_NotPermutationCrossover):
    """
    The children exchange the genes after a random position.
    """

    min_length: ClassVar[int] = 2

    type: Literal["one-split"] = "one-split"


class TwoSplit(_NotPermutationCrossover):
    """
    The children exchange the genes between two random positions.
    """

    min_length: ClassVar[int] = 3

    type: Literal["two-split"] = "two-split"


class Mask(_NotPermutationCrossover):
    """
    The children exchange each gene with a probability of 0.5.
    """

    type: Literal["mask"] = "mask"


class Linear(Operator):
    """
    Three children that are linear combinations of the parents.
    """

    encodings: ClassVar[FrozenSet[str]] = REAL_OR_MIXED

    type: Literal["linear"] = "linear"


class Flat(Operator):
    """
    Each gene has a random value between the ones of the parents.
    """

    encodings: ClassVar[FrozenSet[str]] = REAL_OR_MIXED

    type: Literal["flat"] = "flat"


class Blend(Operator):
    """
    Each gene has a random value in an interval around the ones of the parents.

    :param expansion: How much the interval grows on each side, relative to the distance
        between the parents
    :type expansion: float
    """

    encodings: ClassVar[FrozenSet[str]] = REAL_OR_MIXED

    type: Literal["blend"] = "blend"
    expansion: float = Field(0.1, ge=0)


class Gaussian(Operator):
    """
    Children with a normal distribution around two parents (UNDX).

    :param sigma_xi: Standard deviation along the line between both parents, relative to
        the distance between them
    :type sigma_xi: float
    :param sigma_eta: Standard deviation in the other directions, relative to the
        distance from a third parent to that line. It is divided by the square root of
        the number of genes. With the default values the children are as spread as the
        parents, and with a lower one the population converges sooner
    :type sigma_eta: float
    """

    encodings: ClassVar[FrozenSet[str]] = ONLY_REAL

    type: Literal["gaussian"] = "gaussian"
    sigma_xi: float = Field(0.25, ge=0)
    sigma_eta: float = Field(0.5, ge=0)


class SBX(Operator):
    """
    Simulated binary crossover: the genes are close to the ones of the parents.

    :param eta: How similar the children are to the parents
    :type eta: float
    """

    encodings: ClassVar[FrozenSet[str]] = REAL_OR_MIXED

    type: Literal["sbx"] = "sbx"
    eta: float = Field(15.0, ge=0)


class OX(Operator):
    """
    Order crossover: it preserves which genes are next to each other.
    """

    encodings: ClassVar[FrozenSet[str]] = ONLY_PERMUTATION
    min_length: ClassVar[int] = 2

    type: Literal["ox"] = "ox"


class PMX(Operator):
    """
    Partially mapped crossover: it preserves the position of the genes.
    """

    encodings: ClassVar[FrozenSet[str]] = ONLY_PERMUTATION
    min_length: ClassVar[int] = 2

    type: Literal["pmx"] = "pmx"


class UOBX(Operator):
    """
    Uniform order-based crossover: it preserves the relative order of the genes.
    """

    encodings: ClassVar[FrozenSet[str]] = ONLY_PERMUTATION
    min_length: ClassVar[int] = 2

    type: Literal["uobx"] = "uobx"


class EdgeRecombination(Operator):
    """
    Edge recombination: almost all the neighbours are the ones of one of the parents.
    """

    encodings: ClassVar[FrozenSet[str]] = ONLY_PERMUTATION
    min_length: ClassVar[int] = 2

    type: Literal["edge-recombination"] = "edge-recombination"


class AutoCrossover(Operator):
    """
    Several crossovers for permutations, using more often the ones that work better.

    :param operators: Names of the crossovers
    :type operators: Sequence[str]
    """

    encodings: ClassVar[FrozenSet[str]] = ONLY_PERMUTATION
    min_length: ClassVar[int] = 2

    type: Literal["auto"] = "auto"
    operators: Tuple[Literal["ox", "pmx", "uobx", "edge-recombination"], ...] = Field(
        ("ox", "pmx", "uobx", "edge-recombination"), min_length=2
    )

    _check_operators = field_validator("operators")(_check_different)


class CustomCrossover(Operator):
    """
    Crossover defined by the user.

    :param function: Function that receives the genes of two parents and a random
        generator, and returns the genes of one or more children
    :type function: Callable
    """

    type: Literal["custom"] = "custom"
    function: Callable


# -------------------
# Mutation
# -------------------
class Mutation(Operator):
    """
    Base class of the mutations.

    :param rate: Probability of changing a child, and of changing it again after each
        change. With ``gene-based`` it is calculated from the number of genes and with
        ``population-based`` also from the size of the population
    :type rate: Union[float, str]
    :param adapt_every: Number of generations between two adjustments of the rate, which
        increases when the population loses diversity. By default it does not change
    :type adapt_every: int, optional
    """

    rate: Union[float, Literal["gene-based", "population-based"]] = 0.1
    adapt_every: Optional[int] = Field(None, ge=1)

    @field_validator("rate")
    @classmethod
    def _check_rate(cls, value: Union[float, str]) -> Union[float, str]:
        """
        Check that the rate is a probability.

        :param value: Rate given by the user
        :type value: Union[float, str]
        :return: The same value
        :rtype: Union[float, str]
        :raises ValueError: If it is a number that is not between 0 and 1
        """
        if not isinstance(value, str) and not 0 <= value <= 1:
            raise ValueError("rate should be between 0 and 1")
        return value


class Uniform(Mutation):
    """
    A gene gets any value between its bounds, or any other option if it is categorical.
    The binary genes of a mixed encoding change their value.
    """

    encodings: ClassVar[FrozenSet[str]] = frozenset(
        ["real", "integer", "categorical", "mixed"]
    )

    type: Literal["uniform"] = "uniform"


class Polynomial(Mutation):
    """
    A gene gets a value close to the current one. In a mixed encoding, the genes that are
    not real change as in ``Uniform``.

    :param eta: How close the new value is
    :type eta: float
    """

    encodings: ClassVar[FrozenSet[str]] = REAL_OR_MIXED

    type: Literal["polynomial"] = "polynomial"
    eta: float = Field(20.0, ge=0)


class Flip(Mutation):
    """
    A gene changes from 0 to 1, or from 1 to 0.
    """

    encodings: ClassVar[FrozenSet[str]] = frozenset(["binary"])

    type: Literal["flip"] = "flip"


class Swap(Mutation):
    """
    Two genes exchange their positions.
    """

    encodings: ClassVar[FrozenSet[str]] = ONLY_PERMUTATION
    min_length: ClassVar[int] = 2

    type: Literal["swap"] = "swap"


class Insertion(Mutation):
    """
    A gene moves to another position.
    """

    encodings: ClassVar[FrozenSet[str]] = ONLY_PERMUTATION
    min_length: ClassVar[int] = 2

    type: Literal["insertion"] = "insertion"


class Inversion(Mutation):
    """
    The genes between two positions are reversed.
    """

    encodings: ClassVar[FrozenSet[str]] = ONLY_PERMUTATION
    min_length: ClassVar[int] = 2

    type: Literal["inversion"] = "inversion"


class AutoMutation(Mutation):
    """
    Several mutations for permutations, using more often the ones that work better.

    :param operators: Names of the mutations
    :type operators: Sequence[str]
    """

    encodings: ClassVar[FrozenSet[str]] = ONLY_PERMUTATION
    min_length: ClassVar[int] = 2

    type: Literal["auto"] = "auto"
    operators: Tuple[Literal["swap", "insertion", "inversion"], ...] = Field(
        ("swap", "insertion", "inversion"), min_length=2
    )

    _check_operators = field_validator("operators")(_check_different)


class CustomMutation(Mutation):
    """
    Mutation defined by the user. It is called at most once for each child.

    :param function: Function that receives the genes of an individual and a random
        generator, and returns the new genes
    :type function: Callable
    """

    type: Literal["custom"] = "custom"
    function: Callable


# -------------------
# Replacement
# -------------------
class Diversity(BaseModel):
    """
    The individuals that survive are good or different from the others.

    :param distance: How the difference between two individuals is measured. With
        ``genes`` it compares the genes in the same position. With ``edges``, only for
        permutations, which genes are next to each other, as in a route
    :type distance: str
    :param elite: Number of the best individuals that always survive
    :type elite: int
    :param neighbours: Number of the most similar individuals used to calculate how
        different an individual is
    :type neighbours: int
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["diversity"] = "diversity"
    distance: Literal["genes", "edges"] = "genes"
    elite: int = Field(4, ge=1)
    neighbours: int = Field(5, ge=1)


# -------------------
# Constraints
# -------------------
class AdaptivePenalty(BaseModel):
    """
    The violation of the constraints makes the fitness worse, with a weight that changes.

    A good solution that violates a constraint a little can survive, so the search can
    use the solutions at both sides of the limit. The weight changes to keep the share of
    feasible children between two values. The best solution is always the best feasible
    one, if there is any.

    :param feasible_share: Lowest and highest share of feasible children. Below the first
        one the weight increases, and above the second one it decreases
    :type feasible_share: Tuple[float, float]
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["adaptive-penalty"] = "adaptive-penalty"
    feasible_share: Tuple[float, float] = (0.3, 0.5)

    @field_validator("feasible_share")
    @classmethod
    def _check_feasible_share(cls, value: Tuple[float, float]) -> Tuple[float, float]:
        """
        Check that the shares are sorted.

        :param value: Shares given by the user
        :type value: Tuple[float, float]
        :return: The same values
        :rtype: Tuple[float, float]
        :raises ValueError: If they are not between 0 and 1 or they are not sorted
        """
        if not 0 <= value[0] <= value[1] <= 1:
            raise ValueError(
                "feasible_share should have two values from 0 to 1, sorted"
            )
        return value


# -------------------
# Local search
# -------------------
class LocalSearch(BaseModel):
    """
    Improvement of the best new individuals with a function defined by the user.

    :param function: Function that receives the genes of an individual and returns the
        genes of a similar one with better fitness
    :type function: Callable
    :param size: Number of individuals improved each time
    :type size: int
    :param interval: Number of generations between one use and the next one
    :type interval: int
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    function: Callable
    size: int = Field(1, ge=1)
    interval: int = Field(1, ge=1)


# -------------------
# Backup
# -------------------
class Backup(BaseModel):
    """
    File with the state of the algorithm, to be able to resume it later.

    It is written with the first population, after every interval generations and when
    the algorithm stops. Each time it replaces the previous one.

    :param path: Path to the file
    :type path: Union[str, PathLike]
    :param interval: Number of generations between one backup and the next one
    :type interval: int
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: Path
    interval: int = Field(10, ge=1)
