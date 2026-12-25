from typing import Optional

import numpy as np

from mango_genetic.config import GeneticConfig
from mango_genetic.shared.random_source import RandomSource


class Individual:
    """
    Base class representing an individual in a genetic algorithm.

    An individual contains genes (genetic information), fitness value, and metadata
    about its parents and configuration. The class supports different encoding types
    (real, binary, integer) and provides methods for mutation and genetic operations.

    The attribute ``data`` has the information returned by the evaluator with the
    fitness, if there is any. If the constraints have names, ``violations`` is a
    dictionary with how much each of them is violated, and ``violation`` is the total.

    :param genes: Initial genetic information as numpy array
    :type genes: numpy.ndarray, optional
    :param idx: Unique identifier for the individual
    :type idx: int
    :param parents: Tuple of parent individuals
    :type parents: tuple, optional
    :param config: Configuration object containing genetic algorithm parameters
    :type config: GeneticConfig, optional
    """

    def __init__(self, genes=None, idx: int = 0, parents: tuple = None, config=None):
        self.fitness = None
        self.violation = 0.0
        self.violations = None
        self.data = None
        self.crossover_type = None
        self.mutation_type = (
            config.mutation.type if config and config.mutation else None
        )
        self.idx = idx
        self.config = config
        self.parents_idx = None
        self.parents = parents

        self.encoding = config.encoding.type
        self.min_bound, self.max_bound = config.encoding.bounds
        self.gene_length = config.encoding.length

        self.genes = genes

    @property
    def genes(self) -> np.ndarray:
        """
        Get the genetic information of the individual.

        Returns the numpy array containing the individual's genes. If bounds are set,
        gene values are automatically clipped to stay within the specified range.

        :return: Array containing the individual's genetic information
        :rtype: numpy.ndarray
        """
        return self._genes

    @genes.setter
    def genes(self, value: np.ndarray = None):
        """
        Set the genetic information of the individual.

        Sets the genes array and automatically clips values to bounds if they are defined.
        Updates the individual's hash after setting new genes.

        :param value: New genetic information as numpy array
        :type value: numpy.ndarray, optional
        """
        if (
            value is not None
            and self.max_bound is not None
            and self.min_bound is not None
        ):
            for bound, is_out in [
                (self.max_bound, np.greater(value, self.max_bound)),
                (self.min_bound, np.less(value, self.min_bound)),
            ]:
                value[is_out] = bound if np.ndim(bound) == 0 else bound[is_out]
        self._genes = value
        if self._genes is not None:
            self._hash = self.__hash__()

    @property
    def idx(self) -> int:
        """
        Get the unique identifier of the individual.

        Returns the internal index used to distinguish between different individuals
        in the population.

        :return: Unique identifier for the individual
        :rtype: int
        """
        return self._idx

    @idx.setter
    def idx(self, value: int):
        """
        Set the unique identifier of the individual.

        :param value: New unique identifier
        :type value: int
        """
        self._idx = value

    @property
    def config(self) -> GeneticConfig:
        """
        Get the configuration object for the individual.

        Returns the configuration object containing genetic algorithm parameters
        such as encoding type, bounds, and gene length.

        :return: Configuration object with genetic algorithm parameters
        :rtype: GeneticConfig
        """
        return self._config

    @config.setter
    def config(self, value: GeneticConfig):
        """
        Set the configuration object for the individual.

        :param value: New configuration object
        :type value: GeneticConfig
        """
        self._config = value

    @property
    def parents(self) -> tuple:
        """
        Get the parent individuals of this individual.

        Returns a tuple containing the parent individuals. When parents are set,
        the parents_idx attribute is automatically updated with their indices.

        :return: Tuple of parent individuals
        :rtype: tuple
        """
        return self._parents

    @parents.setter
    def parents(self, value: tuple):
        """
        Set the parent individuals of this individual.

        Sets the parent individuals and automatically updates the parents_idx
        attribute with their indices.

        :param value: Tuple of parent individuals
        :type value: tuple
        """
        self._parents = value
        if self._parents is not None:
            self.parents_idx = tuple([p.idx for p in self.parents])

    @property
    def encoding(self) -> str:
        """
        Get the encoding type for the individual's genes.

        Returns the encoding type used for the genetic representation.
        Supported types include 'real', 'binary', and 'integer'.

        :return: Encoding type string
        :rtype: str
        """
        return self._encoding

    @encoding.setter
    def encoding(self, value):
        """
        Set the encoding type for the individual's genes.

        :param value: Encoding type ('real', 'binary', or 'integer')
        :type value: str
        """
        self._encoding = value

    @property
    def fitness(self) -> float:
        """
        Get the fitness value of the individual.

        Returns the fitness value representing how well this individual
        performs according to the optimization objective. With several objectives it is
        a tuple with one value for each of them.

        :return: Fitness value of the individual
        :rtype: Union[float, tuple]
        """
        return self._fitness

    @fitness.setter
    def fitness(self, value):
        """
        Set the fitness value of the individual.

        :param value: New fitness value
        :type value: float
        """
        self._fitness = value

    @property
    def violation(self) -> float:
        """
        Get how much the individual violates the constraints of the problem.

        :return: Total violation, 0 if the individual is feasible
        :rtype: float
        """
        return self._violation

    @violation.setter
    def violation(self, value: float):
        """
        Set how much the individual violates the constraints of the problem.

        :param value: Total violation, 0 if the individual is feasible
        :type value: float
        """
        self._violation = value

    def set_result(self, result: tuple):
        """
        Set the result of evaluating the individual.

        :param result: Fitness, violation, data and violations
        :type result: tuple
        """
        self.fitness, self.violation, self.data, self.violations = result

    def get_result(self) -> tuple:
        """
        Get the result of evaluating the individual.

        :return: Fitness, violation, data and violations
        :rtype: tuple
        """
        return self.fitness, self.violation, self.data, self.violations

    @property
    def is_feasible(self) -> bool:
        """
        Check if the individual satisfies the constraints of the problem.

        :return: True if the violation is 0
        :rtype: bool
        """
        return self.violation == 0

    @classmethod
    def create_random_individual(
        cls,
        idx: int,
        config: GeneticConfig,
        random_source: Optional[RandomSource] = None,
    ) -> "Individual":
        """
        Create a new individual with randomly generated genes.

        Factory method that creates a new individual with the specified index
        and configuration, then generates random genes based on the encoding type.

        :param idx: Unique identifier for the new individual
        :type idx: int
        :param config: Configuration object containing genetic algorithm parameters
        :type config: GeneticConfig
        :param random_source: Random generators, the global ones by default
        :type random_source: RandomSource, optional
        :return: New individual with random genes
        :rtype: Individual

        Example:
            >>> config = GeneticConfig(...)
            >>> individual = Individual.create_random_individual(idx=0, config=config)
        """
        ind = cls(idx=idx, config=config)

        ind.create_random_genes(random_source)
        return ind

    def create_random_genes(self, random_source: Optional[RandomSource] = None):
        """
        Generate random genes for the individual based on the encoding type.

        Creates random genetic information according to the individual's encoding
        type and configuration bounds. The generated genes are stored in the
        genes attribute.

        The bounds can be different for each gene.

        Supported encoding types:
        - 'real': Continuous values between min_bound and max_bound
        - 'binary': Binary values (0 or 1)
        - 'integer': Integer values between min_bound and max_bound (inclusive)
        - 'permutation': The values from 0 to gene_length - 1 in random order
        - 'categorical': Positions of the options
        - 'mixed': The genes of each part, depending on its type

        :param random_source: Random generators, the global ones by default
        :type random_source: RandomSource, optional
        """
        generator = (random_source or RandomSource()).numpy
        if self.encoding == "permutation":
            self.genes = generator.permutation(self.gene_length)
        elif self.encoding == "mixed":
            parts = self.config.encoding.parts.values()
            self.genes = np.concatenate(
                [self._draw_genes(part, generator) for part in parts]
            ).astype(float)
        else:
            self.genes = self._draw_genes(self.config.encoding, generator)

    @staticmethod
    def _draw_genes(encoding, generator) -> np.ndarray:
        """
        Draw random genes of one type.

        :param encoding: Encoding of the genes, which can not be a permutation nor mixed
        :type encoding: Encoding
        :param generator: Random generator of numpy
        :return: The genes
        :rtype: numpy.ndarray
        """
        min_bound, max_bound = encoding.bounds
        if encoding.type == "real":
            return generator.uniform(min_bound, max_bound, encoding.length)
        if encoding.type == "binary":
            genes = generator.randint(0, 2, encoding.length)
            return np.clip(genes, min_bound, max_bound)
        if np.ndim(min_bound) > 0 or np.ndim(max_bound) > 0:
            min_bound = np.array(min_bound, dtype=int)
            max_bound = np.array(max_bound, dtype=int)
        return generator.randint(min_bound, max_bound + 1, encoding.length)

    def mutate(
        self,
        mutation_prob: float = None,
        random_source: Optional[RandomSource] = None,
    ) -> int:
        """
        Mutate the individual's genes based on the encoding type.

        Applies mutation to the individual's genes with the specified probability.
        The mutation process continues until the probability check fails, meaning
        an individual can have multiple genes mutated in a single call, up to as many
        mutations as genes it has.

        :param mutation_prob: Probability of mutation (0.0 to 1.0)
        :type mutation_prob: float
        :param random_source: Random generators, the global ones by default
        :type random_source: RandomSource, optional
        :return: Number of mutations
        :rtype: int

        Raises:
            NotImplementedError: If encoding type is not supported

        Example:
            >>> individual.mutate(mutation_prob=0.1)  # 10% chance of mutation
        """
        generator = (random_source or RandomSource()).python
        for number in range(self.gene_length):
            if generator.uniform(0, 1) > mutation_prob:
                return number
            if self.encoding == "permutation":
                self._mutate_permutation(generator)
            else:
                self._mutate_gene(generator)
            self._hash = self.__hash__()
        return self.gene_length

    def _mutate_gene(self, generator):
        """
        Mutate one gene, chosen at random, depending on its type.

        :param generator: Random generator
        :raises NotImplementedError: If the type is not supported
        """
        position = generator.randint(0, self.gene_length - 1)
        gene_type = self.encoding
        if gene_type == "mixed":
            gene_type = self.config.encoding.types[position]

        if gene_type == "real":
            self._mutate_real(position, generator)
        elif gene_type == "binary":
            self._mutate_binary(position)
        elif gene_type == "integer":
            self._mutate_integer(position, generator)
        elif gene_type == "categorical":
            self._mutate_categorical(position, generator)
        else:
            raise NotImplementedError(
                f"Mutation is not implemented for encoding {gene_type}"
            )

    def _get_gene_bounds(self, position: int) -> tuple:
        """
        Get the bounds of one gene.

        :param position: Position of the gene
        :type position: int
        :return: Minimum and maximum value of the gene
        :rtype: tuple
        """
        return tuple(
            bound if np.ndim(bound) == 0 else bound[position]
            for bound in (self.min_bound, self.max_bound)
        )

    def _mutate_binary(self, gene_position: int):
        """
        Mutate a binary-encoded gene by flipping its value.

        Changes 0 to 1 or 1 to 0. A gene whose bounds only allow one of the values is
        not changed.

        :param gene_position: Position of the gene
        :type gene_position: int
        """
        value = 1 - self.genes[gene_position]
        min_bound, max_bound = self._get_gene_bounds(gene_position)
        if min_bound <= value <= max_bound:
            self.genes[gene_position] = value

    def _mutate_integer(self, gene_position: int, generator):
        """
        Mutate an integer-encoded gene with a random value.

        Replaces the gene with a new random integer value between the minimum and
        maximum bounds (inclusive).

        :param gene_position: Position of the gene
        :type gene_position: int
        :param generator: Random generator
        """
        min_bound, max_bound = self._get_gene_bounds(gene_position)
        self.genes[gene_position] = generator.randint(int(min_bound), int(max_bound))

    def _mutate_categorical(self, gene_position: int, generator):
        """
        Mutate a categorical gene with any of the other options.

        :param gene_position: Position of the gene
        :type gene_position: int
        :param generator: Random generator
        """
        _, last = self._get_gene_bounds(gene_position)
        value = generator.randint(0, int(last) - 1)
        self.genes[gene_position] = value + (value >= self.genes[gene_position])

    def _mutate_permutation(self, generator):
        """
        Mutate a permutation by changing the order of its genes.

        Two different positions are selected at random. Then, depending on the
        attribute mutation_type, which is the one of the configuration by default:

        - 'swap': The genes in both positions are exchanged
        - 'insertion': The gene in one position is moved to the other
        - 'inversion': The order of the genes between both positions is reversed
        """
        method = self.mutation_type
        origin, target = generator.sample(range(self.gene_length), 2)
        first, last = min(origin, target), max(origin, target)

        if method == "swap":
            self.genes[[first, last]] = self.genes[[last, first]]
        elif method == "insertion":
            shift = -1 if origin < target else 1
            self.genes[first : last + 1] = np.roll(self.genes[first : last + 1], shift)
        else:
            self.genes[first : last + 1] = self.genes[first : last + 1][::-1].copy()

    def _mutate_real(self, gene_position: int, generator):
        """
        Mutate a real-encoded gene.

        The new value depends on the mutation:

        - 'uniform': The gene gets any value between its bounds
        - 'polynomial': The gene gets a value close to the current one

        :param gene_position: Position of the gene
        :type gene_position: int
        :param generator: Random generator
        """
        bounds = self._get_gene_bounds(gene_position)
        if self.config.mutation.type == "polynomial":
            self.genes[gene_position] = self._get_polynomial_value(
                self.genes[gene_position], *bounds, generator
            )
        else:
            self.genes[gene_position] = generator.uniform(*bounds)

    def _get_polynomial_value(
        self, value: float, min_bound: float, max_bound: float, generator
    ) -> float:
        """
        Draw a value close to another one, with the polynomial mutation of Deb.

        The higher eta is, the closer the new value is. The distribution
        takes the bounds into account, so the result is always between them.

        :param value: Current value of the gene
        :type value: float
        :param min_bound: Minimum value of the gene
        :type min_bound: float
        :param max_bound: Maximum value of the gene
        :type max_bound: float
        :param generator: Random generator
        :return: New value of the gene
        :rtype: float
        """
        value_range = max_bound - min_bound
        if value_range == 0:
            return value

        power = self.config.mutation.eta + 1
        draw = generator.random()
        if draw < 0.5:
            to_bound = 1 - (value - min_bound) / value_range
            change = (2 * draw + (1 - 2 * draw) * to_bound**power) ** (1 / power) - 1
        else:
            to_bound = 1 - (max_bound - value) / value_range
            change = 1 - (2 * (1 - draw) + (2 * draw - 1) * to_bound**power) ** (
                1 / power
            )
        return min(max(value + change * value_range, min_bound), max_bound)

    def dominates(self, other: "Individual") -> bool:
        """
        Check if this individual dominates another individual.

        A solution dominates another when:
        - It is equal or better in all objectives
        - It is strictly better in at least one objective

        If the problem has constraints, the individual with the lowest violation
        dominates the other one, and the objectives are only used if it is the same.

        :param other: The other individual to compare against
        :type other: Individual
        :return: True if this individual dominates the other, False otherwise
        :rtype: bool
        """
        if self.violation != other.violation:
            return self.violation < other.violation

        directions = np.atleast_1d(self.config.objective)
        signs = np.where(directions == "max", -1, 1)
        difference = signs * np.subtract(self.fitness, other.fitness)
        return bool(np.all(difference <= 0) and np.any(difference < 0))

    def copy(self) -> "Individual":
        """
        Create a deep copy of the individual.

        Creates a new individual with the same genetic information, index,
        configuration, and parent information as this individual.

        :return: A new individual that is a copy of this one
        :rtype: Individual

        Example:
            >>> original = Individual(genes=np.array([1, 2, 3]), idx=0)
            >>> copy = original.copy()
            >>> copy.genes[0] = 5
            >>> print(original.genes[0])  # Still 1
        """
        return Individual(
            genes=self.genes.copy(),
            idx=self.idx,
            config=self.config,
            parents=self.parents,
        )

    def __hash__(self):
        """
        Calculate the hash of the individual based on its genetic information.

        The hash is calculated from the byte representation of the individual's genes,
        ensuring that only individuals with identical genetic information have the same hash.
        This enables efficient comparison and storage in hash-based data structures.

        :return: Hash value based on the individual's genes
        :rtype: int
        """
        return hash(self.genes.tobytes())

    def __eq__(self, other) -> bool:
        """
        Compare two individuals for equality based on their genetic information.

        Uses pre-generated hash values for fast comparison. The comparison is based
        on genotype (genetic information) rather than phenotype (fitness/behavior),
        as individuals with different genotypes should be considered distinct for
        genetic diversity and crossover purposes.

        :param other: The other individual to compare against
        :type other: Individual
        :return: True if individuals have identical genetic information, False otherwise
        :rtype: bool
        """
        if isinstance(other, self.__class__):
            return self._hash == other._hash

        return False

    def __repr__(self):
        """
        Return a string representation of the individual.

        :return: String representation showing the individual's index
        :rtype: str
        """
        return f"Individual {self.idx}"
