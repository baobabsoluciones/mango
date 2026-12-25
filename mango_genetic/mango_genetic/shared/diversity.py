from typing import Callable

import numpy as np

from mango_genetic.config import Diversity
from mango_genetic.config.encodings import Encoding


def get_survivors(
    genes: np.ndarray, size: int, encoding: Encoding, replacement: Diversity
) -> np.ndarray:
    """
    Choose the individuals that survive by their fitness and by how different they are.

    The individuals are removed one by one, as proposed by Vidal et al. (2012). The one
    removed has the worst sum of its position by fitness and its position by the distance
    to the most similar individuals, which are calculated again each time.

    :param genes: Matrix with the genes of an individual in each row, from the best to
        the worst one
    :type genes: numpy.ndarray
    :param size: Number of individuals that survive
    :type size: int
    :param encoding: Encoding of the genes
    :type encoding: Encoding
    :param replacement: Parameters of the replacement
    :type replacement: Diversity
    :return: Positions of the individuals that survive, from the best to the worst one
    :rtype: numpy.ndarray
    """
    number = len(genes)
    if number <= size:
        return np.arange(number)

    distances = get_distances(genes, encoding, replacement.distance)
    np.fill_diagonal(distances, np.inf)
    neighbours = min(replacement.neighbours, size)
    elite = min(replacement.elite, size)
    nearest = np.sort(distances, axis=1)[:, :neighbours]
    diversity = nearest.mean(axis=1)
    alive = np.arange(number)

    while len(alive) > size:
        most_diverse_first = np.argsort(-diversity[alive], kind="stable")
        ranks = np.empty(len(alive))
        ranks[most_diverse_first] = np.arange(len(alive))
        score = np.arange(len(alive)) + (1 - elite / len(alive)) * ranks
        position = elite + np.argmax(score[elite:])
        removed = alive[position]
        alive = np.delete(alive, position)

        changed = alive[distances[alive, removed] <= nearest[alive, -1]]
        distances[:, removed] = np.inf
        nearest[changed] = np.partition(
            distances[np.ix_(changed, alive)], neighbours - 1, axis=1
        )[:, :neighbours]
        nearest[changed] = np.sort(nearest[changed], axis=1)
        diversity[changed] = nearest[changed].mean(axis=1)
    return alive


def get_distances(genes: np.ndarray, encoding: Encoding, distance: str) -> np.ndarray:
    """
    Calculate how different each individual is from the others.

    :param genes: Matrix with the genes of an individual in each row
    :type genes: numpy.ndarray
    :param encoding: Encoding of the genes
    :type encoding: Encoding
    :param distance: ``edges`` for the share of genes whose neighbours are different, or
        ``genes`` for the average difference of the genes. The difference is relative to
        the bounds if the genes are numbers, and 0 or 1 otherwise
    :type distance: str
    :return: Matrix with the distances, from 0 to 1
    :rtype: numpy.ndarray
    """
    if distance == "edges":
        return _get_edge_distances(genes)
    if encoding.type in ("permutation", "categorical", "binary"):
        return _compare(genes, lambda one, others: others != one)

    lower, upper = (np.asarray(bound, dtype=float) for bound in encoding.bounds)
    scale = np.where(upper > lower, upper - lower, 1.0)
    if encoding.type != "mixed":
        genes = genes / scale
        return _compare(genes, lambda one, others: np.abs(others - one))

    is_category = np.array(encoding.types) == "categorical"
    scale[is_category] = 1.0
    genes = genes / scale
    return _compare(
        genes,
        lambda one, others: np.where(is_category, others != one, np.abs(others - one)),
    )


def _compare(genes: np.ndarray, get_differences: Callable) -> np.ndarray:
    """
    Compare each individual with the others.

    :param genes: Matrix with an individual in each row
    :type genes: numpy.ndarray
    :param get_differences: Function that receives an individual and a matrix with
        others, and returns a matrix with the difference in each gene
    :type get_differences: Callable
    :return: Symmetric matrix with the average difference
    :rtype: numpy.ndarray
    """
    distances = np.zeros((len(genes), len(genes)))
    for i in range(len(genes) - 1):
        others = get_differences(genes[i], genes[i + 1 :]).mean(axis=1)
        distances[i, i + 1 :] = distances[i + 1 :, i] = others
    return distances


def _get_edge_distances(genes: np.ndarray) -> np.ndarray:
    """
    Calculate the share of pairs of consecutive genes that are not in other individuals.

    The last gene is next to the first one, and the direction does not matter.

    :param genes: Matrix with a permutation in each row
    :type genes: numpy.ndarray
    :return: Matrix with the distances, from 0 to 1
    :rtype: numpy.ndarray
    """
    following = np.empty_like(genes)
    previous = np.empty_like(genes)
    np.put_along_axis(following, genes, np.roll(genes, -1, axis=1), axis=1)
    np.put_along_axis(previous, genes, np.roll(genes, 1, axis=1), axis=1)
    both = np.stack((following, previous), axis=1)
    return _compare(both, lambda one, others: (others != one[0]).all(axis=1))
