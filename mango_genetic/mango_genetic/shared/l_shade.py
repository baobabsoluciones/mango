import numpy as np

from mango_genetic.config import LSHADE
from mango_genetic.shared.random_source import RandomSource

DEVIATION = 0.1


class DifferentialEvolution:
    """
    Creates new solutions with the differential evolution of L-SHADE.

    The change of each solution is proportional to the differences between other
    solutions, so it adapts to the scale and the correlation of the genes. The scaling
    factor of these differences and the share of genes that change are random numbers
    around the values that gave better solutions in the previous generations.

    :param config: Parameters of the algorithm
    :type config: LSHADE
    :param length: Number of genes
    :type length: int
    """

    def __init__(self, config: LSHADE, length: int):
        self._config = config
        self._scales = np.full(config.memory_size, 0.5)
        self._rates = np.full(config.memory_size, 0.5)
        self._position = 0
        self._archive = np.empty((0, length))
        self._used = None

    def create(
        self,
        genes: np.ndarray,
        best_first: np.ndarray,
        bounds: tuple,
        random: RandomSource,
    ) -> np.ndarray:
        """
        Create a new solution from each one.

        The ones out of the bounds are moved to the middle point between the bound and
        the original solution.

        :param genes: Matrix with a solution in each row
        :type genes: numpy.ndarray
        :param best_first: Positions that sort the solutions from best to worst
        :type best_first: numpy.ndarray
        :param bounds: Minimum and maximum values of the genes
        :type bounds: tuple
        :param random: Random number generators
        :type random: RandomSource
        :return: Matrix with the new solutions, in the same order
        :rtype: numpy.ndarray
        """
        size, length = genes.shape
        generator = random.numpy
        memory = generator.randint(0, len(self._scales), size)
        rates = np.clip(generator.normal(self._rates[memory], DEVIATION), 0, 1)
        scales = self._draw_scales(self._scales[memory], generator)
        self._used = scales, rates

        number_of_best = max(2, round(self._config.best_share * size))
        best = genes[best_first[generator.randint(0, number_of_best, size)]]
        own = np.arange(size)
        first = (own + generator.randint(1, size, size)) % size
        everyone = np.concatenate((genes, self._archive))
        second = generator.randint(0, len(everyone) - 2, size)
        for excluded in np.sort((own, first), axis=0):
            second += second >= excluded

        changes = best - genes + genes[first] - everyone[second]
        children = genes + scales[:, None] * changes
        lower, upper = bounds
        children = np.where(children < lower, (genes + lower) / 2, children)
        children = np.where(children > upper, (genes + upper) / 2, children)

        is_changed = generator.random_sample((size, length)) < rates[:, None]
        is_changed[own, generator.randint(0, length, size)] = True
        return np.where(is_changed, children, genes)

    @staticmethod
    def _draw_scales(centers: np.ndarray, generator: np.random.RandomState):
        """
        Draw scaling factors with a Cauchy distribution, between 0 and 1.

        :param centers: Center of the distribution of each factor
        :type centers: numpy.ndarray
        :param generator: Random number generator
        :type generator: numpy.random.RandomState
        :return: Factors, drawn again until they are greater than 0
        :rtype: numpy.ndarray
        """
        scales = np.zeros(len(centers))
        while True:
            pending = np.flatnonzero(scales <= 0)
            if len(pending) == 0:
                return np.minimum(scales, 1)
            drawn = generator.standard_cauchy(len(pending))
            scales[pending] = centers[pending] + DEVIATION * drawn

    def learn(self, improvements: np.ndarray, genes: np.ndarray, random: RandomSource):
        """
        Remember the parameters that gave better solutions, and the replaced solutions.

        :param improvements: How much better each new solution is than the original one,
            0 if it is not better
        :type improvements: numpy.ndarray
        :param genes: Matrix with the original solutions
        :type genes: numpy.ndarray
        :param random: Random number generators
        :type random: RandomSource
        """
        is_better = improvements > 0
        if not is_better.any():
            return
        weights = improvements[is_better]
        finite = weights[np.isfinite(weights)]
        weights = np.minimum(weights, finite.max() if len(finite) > 0 else 1.0)
        weights = weights / weights.max()
        for memory, used in zip((self._scales, self._rates), self._used):
            values = used[is_better]
            total = (weights * values).sum()
            memory[self._position] = (
                (weights * values**2).sum() / total if total > 0 else 0.0
            )
        self._position = (self._position + 1) % len(self._scales)

        self._archive = np.concatenate((self._archive, genes[is_better]))
        size = round(self._config.archive_rate * len(genes))
        if len(self._archive) > size:
            kept = random.numpy.permutation(len(self._archive))[:size]
            self._archive = self._archive[kept]

    def get_state(self) -> dict:
        """
        Get everything that is needed to continue later.

        :return: Values that can be converted to JSON
        :rtype: dict
        """
        return {
            "scales": self._scales.tolist(),
            "rates": self._rates.tolist(),
            "position": self._position,
            "archive": self._archive.tolist(),
        }

    def set_state(self, state: dict):
        """
        Continue from a previous state.

        :param state: Result of get_state
        :type state: dict
        :raises ValueError: If the size of the memory is different
        """
        if len(state["scales"]) != self._config.memory_size:
            raise ValueError(
                f"The backup can not be used with this configuration, because its "
                f"memory_size is {len(state['scales'])} instead of "
                f"{self._config.memory_size}"
            )
        self._scales = np.array(state["scales"])
        self._rates = np.array(state["rates"])
        self._position = state["position"]
        self._archive = np.reshape(state["archive"], (-1, self._archive.shape[1]))
