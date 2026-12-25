import tomllib
from os import PathLike
from typing import Annotated, Any, Callable, Literal, Optional, Tuple, Union

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    model_validator,
)

from mango_genetic.config.encodings import (
    Binary,
    Categorical,
    Integer,
    Mixed,
    Permutation,
    Real,
)
from mango_genetic.config.operators import (
    LSHADE,
    OX,
    PMX,
    SBX,
    UOBX,
    AdaptivePenalty,
    AutoCrossover,
    AutoMutation,
    Backup,
    Blend,
    CustomCrossover,
    CustomMutation,
    Diversity,
    EdgeRecombination,
    Elitism,
    Flat,
    Flip,
    Gaussian,
    Insertion,
    Inversion,
    Linear,
    LocalSearch,
    Mask,
    OneSplit,
    Order,
    Polynomial,
    RandomSelection,
    Rank,
    Roulette,
    Swap,
    Tournament,
    TwoSplit,
    Uniform,
)

DEFAULT_MUTATIONS = {
    "real": Uniform,
    "integer": Uniform,
    "binary": Flip,
    "permutation": Inversion,
    "categorical": Uniform,
    "mixed": Uniform,
}
GENETIC_PARAMETERS = (
    "crossover",
    "mutation",
    "selection",
    "replacement",
    "offspring_size",
)
L_SHADE_INDIVIDUALS_PER_GENE = 18


def _accept_shortcuts(custom: Optional[type] = None) -> BeforeValidator:
    """
    Create a validator that allows shorter ways to choose an operator.

    A name or a class are the operator with its default parameters. A function is the
    operator defined by the user, if there is one.

    :param custom: Class of the operator defined by the user
    :type custom: type, optional
    :return: The validator
    :rtype: BeforeValidator
    """

    def convert(value: Any) -> Any:
        if isinstance(value, str):
            return {"type": value}
        if isinstance(value, type) and issubclass(value, BaseModel):
            return value()
        if custom is not None and callable(value):
            return custom(function=value)
        return value

    return BeforeValidator(convert)


Direction = Literal["min", "max"]
AnyEncoding = Annotated[
    Union[Real, Integer, Binary, Permutation, Categorical, Mixed],
    Field(discriminator="type"),
]
AnySelection = Annotated[
    Union[RandomSelection, Elitism, Rank, Order, Roulette, Tournament],
    Field(discriminator="type"),
    _accept_shortcuts(),
]
AnyCrossover = Annotated[
    Union[
        OneSplit,
        TwoSplit,
        Mask,
        Linear,
        Flat,
        Blend,
        Gaussian,
        SBX,
        OX,
        PMX,
        UOBX,
        EdgeRecombination,
        AutoCrossover,
        CustomCrossover,
    ],
    Field(discriminator="type"),
    _accept_shortcuts(CustomCrossover),
]
AnyMutation = Annotated[
    Union[
        Uniform,
        Polynomial,
        Flip,
        Swap,
        Insertion,
        Inversion,
        AutoMutation,
        CustomMutation,
    ],
    Field(discriminator="type"),
    _accept_shortcuts(CustomMutation),
]
AnyAlgorithm = Union[
    Literal["genetic"],
    Annotated[
        LSHADE,
        BeforeValidator(
            lambda value: LSHADE() if value in ("l-shade", LSHADE) else value
        ),
    ],
]
AnyConstraints = Union[
    Literal["feasible-first"],
    Annotated[
        AdaptivePenalty,
        BeforeValidator(
            lambda value: (
                AdaptivePenalty()
                if value in ("adaptive-penalty", AdaptivePenalty)
                else value
            )
        ),
    ],
]
AnyReplacement = Union[
    Literal["elitist", "elitist-stochastic", "random", "only-offspring"],
    Annotated[
        Diversity,
        BeforeValidator(
            lambda value: Diversity() if value in ("diversity", Diversity) else value
        ),
    ],
]


class GeneticConfig(BaseModel):
    """
    Configuration of a genetic algorithm.

    The operators are objects with their own parameters. If the default ones are enough,
    their name can be used instead, such as ``crossover="mask"``. A function can be used
    as crossover, mutation, repair or local search.

    :param objective: Direction of the optimization, ``min`` or ``max``. With several
        objectives, a sequence with the direction of each of them
    :type objective: Union[str, Sequence[str]]
    :param several_objectives: How the solutions are compared if there are several
        objectives. With ``pareto`` the result is the Pareto front. With ``priority``
        there is a single best solution: the first objective is the most important one,
        and each of the others is only used if the previous ones are equal
    :type several_objectives: str
    :param encoding: Type, number and bounds of the genes
    :type encoding: Union[Real, Integer, Binary, Permutation, Categorical, Mixed]
    :param algorithm: ``genetic`` for a genetic algorithm, whose operators are the other
        parameters, or ``l-shade`` for a differential evolution, only for real genes,
        that does not use them
    :type algorithm: Union[str, LSHADE]
    :param crossover: How the children are created from their parents. It is required in
        the genetic algorithm
    :type crossover: Union[Operator, str, Callable]
    :param mutation: How the children are changed. The default one depends on the
        encoding: ``Uniform``, ``Flip`` or ``Inversion``
    :type mutation: Union[Mutation, str, Callable], optional
    :param selection: How the parents are selected
    :type selection: Union[Selection, str]
    :param replacement: Which individuals survive: ``elitist``, ``diversity``,
        ``elitist-stochastic``, ``random`` or ``only-offspring``
    :type replacement: Union[str, Diversity]
    :param constraints: How the solutions that violate the constraints are compared. With
        ``feasible-first`` they are worse than any feasible one. With
        ``adaptive-penalty`` their fitness gets worse with the violation
    :type constraints: Union[str, AdaptivePenalty]
    :param population_size: Number of individuals of the population
    :type population_size: int
    :param offspring_size: Number of children of each generation, population_size by
        default
    :type offspring_size: int, optional
    :param avoid_duplicates: If the children with the same genes as another individual
        are discarded. It is true by default, except with the replacement
        ``only-offspring``
    :type avoid_duplicates: bool
    :param cache_size: Number of solutions whose fitness is remembered, to not evaluate
        them again. Use 0 if the fitness is random
    :type cache_size: int
    :param repair: Function that receives the genes of an individual and returns valid
        ones. It is applied to every solution before calculating its fitness
    :type repair: Callable, optional
    :param local_search: Function that improves a solution, or object with the function
        and its parameters
    :type local_search: Union[LocalSearch, Callable], optional
    :param max_generations: Maximum number of generations
    :type max_generations: int
    :param time_limit: Maximum time of each run, in seconds. The evaluations that have
        started are not interrupted
    :type time_limit: float, optional
    :param max_stagnation: Generations in a row without improving the best solution
        after which the algorithm stops. With several objectives, generations without
        improving the hypervolume by at least 0.01 %
    :type max_stagnation: int, optional
    :param max_evaluations: Maximum number of solutions evaluated since the beginning
    :type max_evaluations: int, optional
    :param target_fitness: The algorithm stops when the best solution is feasible and
        its fitness is this one or better
    :type target_fitness: float, optional
    :param reference_point: Value of each objective from which the hypervolume is
        measured, which has to be worse than the solutions of interest. By default it is
        calculated from the first population. Only with several objectives
    :type reference_point: Sequence[float], optional
    :param on_generation: Function called after each generation, which receives the
        population. It can stop the algorithm with ``population.cancel()``
    :type on_generation: Callable, optional
    :param seed: Seed of the random numbers, to be able to reproduce the results. By
        default the global generators are used
    :type seed: int, optional
    :param workers: Number of processes used to calculate the fitness
    :type workers: int
    :param on_error: What to do when a solution can not be evaluated, because there is
        an exception, its fitness is not a number, its process dies or it takes more
        than evaluation_timeout. With ``raise`` the algorithm stops with the error, and
        with ``discard`` it continues with the other solutions
    :type on_error: str
    :param evaluation_timeout: Maximum time of the evaluation of a solution, in seconds.
        It uses other processes even if workers is 1
    :type evaluation_timeout: float, optional
    :param log_interval: Generations between two log messages. By default, only the
        start and the end are logged
    :type log_interval: int, optional
    :param backup: Path of the file where the state is saved to be able to resume the
        algorithm, or object with the path and its parameters
    :type backup: Union[Backup, str, PathLike], optional

    Raises:
        ValidationError: If any value, or the combination of some of them, is not valid.
            It is a subclass of ValueError

    Example:
        >>> config = GeneticConfig(
        ...     objective="min",
        ...     encoding=Real(length=10, lower=-5, upper=5),
        ...     crossover=SBX(eta=15),
        ...     mutation=Polynomial(rate=0.3),
        ... )
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    objective: Union[Direction, Annotated[Tuple[Direction, ...], Field(min_length=2)]]
    several_objectives: Literal["pareto", "priority"] = "pareto"
    encoding: AnyEncoding
    algorithm: AnyAlgorithm = "genetic"
    crossover: Optional[AnyCrossover] = None
    mutation: Optional[AnyMutation] = None
    selection: AnySelection = Tournament()
    replacement: AnyReplacement = "elitist"
    constraints: AnyConstraints = "feasible-first"
    population_size: int = Field(100, ge=2)
    offspring_size: Optional[int] = Field(None, ge=1)
    avoid_duplicates: bool = True
    cache_size: int = Field(10_000, ge=0)
    repair: Optional[Callable] = None
    local_search: Annotated[
        Optional[LocalSearch],
        BeforeValidator(
            lambda value: (LocalSearch(function=value) if callable(value) else value)
        ),
    ] = None
    max_generations: int = Field(500, ge=0)
    time_limit: Optional[float] = Field(None, gt=0)
    max_stagnation: Optional[int] = Field(None, ge=1)
    max_evaluations: Optional[int] = Field(None, ge=1)
    target_fitness: Optional[float] = Field(None, allow_inf_nan=False)
    reference_point: Optional[
        Tuple[Annotated[float, Field(allow_inf_nan=False)], ...]
    ] = None
    on_generation: Optional[Callable] = None
    seed: Optional[int] = Field(None, ge=0, lt=2**32)
    workers: int = Field(1, ge=1)
    on_error: Literal["raise", "discard"] = "raise"
    evaluation_timeout: Optional[float] = Field(None, gt=0)
    log_interval: Optional[int] = Field(None, ge=1)
    backup: Annotated[
        Optional[Backup],
        BeforeValidator(
            lambda value: (
                Backup(path=value) if isinstance(value, (str, PathLike)) else value
            )
        ),
    ] = None

    @classmethod
    def from_toml(cls, path: Union[str, PathLike], **changes) -> "GeneticConfig":
        """
        Create the configuration from a TOML file.

        :param path: Path to the file
        :type path: Union[str, PathLike]
        :param changes: Parameters that replace the ones of the file, or that can not be
            in it, such as functions
        :return: The configuration
        :rtype: GeneticConfig

        Example:
            >>> config = GeneticConfig.from_toml("ga.toml", repair=repair, seed=1)
        """
        with open(path, "rb") as file:
            return cls(**{**tomllib.load(file), **changes})

    @model_validator(mode="before")
    @classmethod
    def _set_defaults(cls, values: Any) -> Any:
        """
        Set the values that depend on other parameters.

        :param values: Parameters given by the user
        :type values: Any
        :return: The parameters with the default mutation of the encoding, and the
            default value of avoid_duplicates for the replacement
        :rtype: Any
        """
        if not isinstance(values, dict):
            return values
        algorithm = values.get("algorithm") or "genetic"
        if algorithm != "genetic":
            values = {"avoid_duplicates": False, **values}
            length = cls._get_from_encoding(values, "length")
            if isinstance(length, int) and length > 0:
                size = L_SHADE_INDIVIDUALS_PER_GENE * length
                values = {"population_size": size, **values}
            return values
        if values.get("replacement") == "only-offspring":
            values = {"avoid_duplicates": False, **values}
        if values.get("mutation") is not None:
            return values
        name = cls._get_from_encoding(values, "type")
        if name not in DEFAULT_MUTATIONS:
            return values
        return {**values, "mutation": DEFAULT_MUTATIONS[name]()}

    @staticmethod
    def _get_from_encoding(values: dict, name: str) -> Any:
        """
        Get a parameter of the encoding before it is validated.

        :param values: Parameters given by the user
        :type values: dict
        :param name: Name of the parameter
        :type name: str
        :return: Its value, or None if it does not have it
        :rtype: Any
        """
        encoding = values.get("encoding")
        if isinstance(encoding, dict):
            return encoding.get(name)
        return getattr(encoding, name, None)

    @model_validator(mode="after")
    def _check_combinations(self):
        """
        Check that the parameters can be used together.

        :raises ValueError: If any combination is not valid
        """
        if self.algorithm != "genetic":
            self._check_l_shade()
        elif self.crossover is None:
            raise ValueError("crossover is required")
        for name in ("crossover", "mutation"):
            operator = getattr(self, name)
            if operator is None:
                continue
            if self.encoding.type not in operator.encodings:
                raise ValueError(
                    f"The {name} {operator.type} can not be used with the encoding "
                    f"{self.encoding.type}. It works with: "
                    f"{', '.join(sorted(operator.encodings))}"
                )
            if self.encoding.length < operator.min_length:
                raise ValueError(
                    f"The {name} {operator.type} needs at least {operator.min_length} "
                    f"genes, but there are {self.encoding.length}"
                )

        size = getattr(self.selection, "size", 1)
        if self.selection.type == "tournament" and size > self.population_size:
            raise ValueError(
                f"The size of the tournament ({size}) can not be greater than "
                f"population_size ({self.population_size})"
            )

        if (
            getattr(self.replacement, "distance", None) == "edges"
            and self.encoding.type != "permutation"
        ):
            raise ValueError(
                f"The distance edges can not be used with the encoding "
                f"{self.encoding.type}. It works with: permutation"
            )
        if self.replacement == "only-offspring":
            self._check_only_offspring()
        if self.uses_pareto:
            self._check_multiobjective()
        elif self.reference_point is not None:
            raise ValueError(
                "reference_point can only be used with several objectives without "
                "priorities"
            )
        if self.several_objectives == "priority":
            self._check_priority()
        if self.constraints != "feasible-first":
            if self.is_multiobjective:
                raise ValueError(
                    "adaptive-penalty can not be used with several objectives"
                )
            if self.algorithm != "genetic":
                raise ValueError(
                    f"adaptive-penalty can not be used with {self.algorithm.type}"
                )
        return self

    def _check_l_shade(self):
        """
        Check that the parameters can be used with the differential evolution.

        :raises ValueError: If any parameter is not valid with it
        """
        name = self.algorithm.type
        if self.encoding.type != "real":
            raise ValueError(
                f"The algorithm {name} can not be used with the encoding "
                f"{self.encoding.type}. It works with: real"
            )
        unused = [
            parameter
            for parameter in GENETIC_PARAMETERS
            if parameter in self.model_fields_set
            and getattr(self, parameter) is not None
        ]
        if unused:
            raise ValueError(f"The algorithm {name} does not use {', '.join(unused)}")
        if self.avoid_duplicates:
            raise ValueError(f"avoid_duplicates can not be used with {name}")
        if self.uses_pareto:
            raise ValueError(
                f"The algorithm {name} can only be used with several objectives if "
                f"they have priorities"
            )
        if self.population_size < self.algorithm.final_population_size:
            raise ValueError(
                f"population_size ({self.population_size}) can not be lower than "
                f"final_population_size ({self.algorithm.final_population_size})"
            )

    def _check_only_offspring(self):
        """
        Check that there are enough children to replace the whole population.

        :raises ValueError: If any parameter is not valid with this replacement
        """
        if self.avoid_duplicates:
            raise ValueError(
                "avoid_duplicates can not be used with the replacement only-offspring, "
                "as there may not be enough different children"
            )
        if self.number_of_children < self.population_size:
            raise ValueError(
                f"The replacement only-offspring needs offspring_size "
                f"({self.offspring_size}) to be at least population_size "
                f"({self.population_size})"
            )

    def _check_priority(self):
        """
        Check that no parameter needs a single fitness value for each individual.

        :raises ValueError: If any parameter is not valid with priorities
        """
        if not self.is_multiobjective:
            raise ValueError("priority can only be used with several objectives")
        if self.mutation is not None and self.mutation.adapt_every is not None:
            raise ValueError("adapt_every can not be used with several objectives")
        if self.target_fitness is not None:
            raise ValueError("target_fitness can not be used with several objectives")

    def _check_multiobjective(self):
        """
        Check that no parameter needs a single fitness value for each individual.

        :raises ValueError: If any parameter is not valid with several objectives
        """
        if not self.selection.several_objectives:
            raise ValueError(
                f"The selection {self.selection.type} can not be used with several "
                f"objectives"
            )
        if self.replacement != "elitist":
            raise ValueError(
                "With several objectives the replacement has to be elitist"
            )
        if self.mutation.adapt_every is not None:
            raise ValueError("adapt_every can not be used with several objectives")
        for name in ("crossover", "mutation"):
            if getattr(self, name).type == "auto":
                raise ValueError(
                    f"The {name} auto can not be used with several objectives"
                )
        if self.target_fitness is not None:
            raise ValueError(
                "target_fitness can not be used with several objectives, as there is "
                "not a single best solution. Use max_stagnation, max_generations, "
                "max_evaluations or time_limit"
            )
        if self.reference_point is not None:
            if len(self.reference_point) != len(self.objective):
                raise ValueError(
                    f"reference_point has {len(self.reference_point)} values, but "
                    f"there are {len(self.objective)} objectives"
                )

    @property
    def is_multiobjective(self) -> bool:
        """
        Check if there are several objectives.

        :return: True if there is more than one objective
        :rtype: bool
        """
        return isinstance(self.objective, tuple)

    @property
    def uses_pareto(self) -> bool:
        """
        Check if there are several objectives without priorities.

        :return: True if the result is a Pareto front
        :rtype: bool
        """
        return self.is_multiobjective and self.several_objectives == "pareto"

    @property
    def number_of_children(self) -> int:
        """
        Get the number of children of each generation.

        :return: offspring_size, or population_size if it is not set
        :rtype: int
        """
        return self.offspring_size or self.population_size
