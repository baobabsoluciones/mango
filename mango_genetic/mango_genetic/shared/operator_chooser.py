from typing import Dict, Iterable, List, Optional

import numpy as np

from mango_genetic.shared.random_source import RandomSource

LEARNING_RATE = 0.1
EXPLORATION = 0.1


class OperatorChooser:
    """
    Chooses between several operators, more often the ones that give better children.

    The reward of an operator in a generation is the average improvement of its children
    over their parents, divided by the sum of the averages of all the operators. This
    way it does not depend on the scale of the fitness. The quality of an operator is a
    moving average of its rewards, and its share is proportional to it. A part of the
    choices is always random, as an operator can be useful later.

    :param names: Names of the operators
    :type names: Iterable[str]
    """

    def __init__(self, names: Iterable[str]):
        self.names = list(names)
        self._quality = np.full(len(self.names), 1 / len(self.names))

    @property
    def shares(self) -> Dict[str, float]:
        """
        Get the probability of choosing each operator.

        :return: Probability of each name
        :rtype: Dict[str, float]
        """
        return dict(zip(self.names, self._get_probabilities().tolist()))

    def _get_probabilities(self) -> np.ndarray:
        """
        Calculate the probabilities from the quality of the operators.

        :return: Probability of each operator, in the same order as the names
        :rtype: numpy.ndarray
        """
        learned = self._quality / self._quality.sum()
        return EXPLORATION / len(self.names) + (1 - EXPLORATION) * learned

    def choose(self, random_source: RandomSource, number: int) -> List[str]:
        """
        Choose several operators.

        :param random_source: Random generators
        :type random_source: RandomSource
        :param number: Number of operators
        :type number: int
        :return: Names of the operators, which can be repeated
        :rtype: List[str]
        """
        positions = random_source.numpy.choice(
            len(self.names), size=number, p=self._get_probabilities()
        )
        return [self.names[position] for position in positions]

    def update(self, used: Iterable[Optional[str]], improvements: Iterable[float]):
        """
        Learn from the children of one generation.

        If no child is better than its parents nothing changes.

        :param used: Operator used to create each child, None to ignore the child
        :type used: Iterable[Optional[str]]
        :param improvements: Difference between the fitness of each child and the one of
            its best parent, 0 if it is not better
        :type improvements: Iterable[float]
        """
        total = np.zeros(len(self.names))
        count = np.zeros(len(self.names))
        for name, improvement in zip(used, improvements):
            if name is not None:
                position = self.names.index(name)
                total[position] += improvement
                count[position] += 1

        is_used = count > 0
        if not total.any():
            return
        rewards = total[is_used] / count[is_used]
        rewards *= self._quality[is_used].sum() / rewards.sum()
        self._quality[is_used] += LEARNING_RATE * (rewards - self._quality[is_used])

    def get_state(self) -> dict:
        """
        Get what has been learned, to continue later.

        :return: Quality of each operator, which can be converted to JSON
        :rtype: dict
        """
        return dict(zip(self.names, self._quality.tolist()))

    def set_state(self, state: Optional[dict]):
        """
        Continue from a previous state.

        If the operators are not the same, the state is ignored.

        :param state: Result of get_state
        :type state: dict, optional
        """
        if state is not None and set(state) == set(self.names):
            self._quality = np.array([state[name] for name in self.names])
