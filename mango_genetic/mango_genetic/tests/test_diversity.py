import tempfile
from pathlib import Path
from unittest import TestCase

import numpy as np

from mango_genetic.config import (
    Binary,
    Categorical,
    Diversity,
    GeneticConfig,
    Integer,
    Mixed,
    Permutation,
    Real,
)
from mango_genetic.population import Islands, Population
from mango_genetic.shared.diversity import get_distances, get_survivors
from mango_genetic.tests.test_backup import get_state
from mango_genetic.tests.test_operators import build_config


def tour_length(genes, points=np.random.default_rng(3).random((15, 2))):
    route = points[genes]
    return float(np.hypot(*(route - np.roll(route, -1, axis=0)).T).sum())


def get_expected_survivors(distances, size, elite, neighbours):
    alive = list(range(len(distances)))
    while len(alive) > size:
        diversity = [
            np.mean(sorted(distances[i][j] for j in alive if j != i)[:neighbours])
            for i in alive
        ]
        order = sorted(range(len(alive)), key=lambda i: (-diversity[i], i))
        scores = [
            i + (1 - elite / len(alive)) * order.index(i) if i >= elite else -1
            for i in range(len(alive))
        ]
        alive.pop(scores.index(max(scores)))
    return alive


class TestDistances(TestCase):
    def check(self, encoding, genes, expected, distance="genes"):
        result = get_distances(np.array(genes), encoding, distance)
        np.testing.assert_allclose(result[0], [0, *expected])
        np.testing.assert_array_equal(result, result.T)
        self.assertEqual(result.diagonal().tolist(), [0] * len(genes))

    def test_edges(self):
        genes = [[0, 1, 2, 3, 4], [2, 3, 4, 0, 1], [1, 0, 4, 3, 2], [0, 2, 1, 3, 4]]
        genes.append([0, 2, 4, 1, 3])
        self.check(Permutation(length=5), genes, [0, 0, 0.4, 1], "edges")

    def test_lower_bound_is_not_zero(self):
        self.check(
            Integer(length=2, lower=[-2, 6], upper=[2, 10]),
            [[-2, 6], [2, 10], [0, 7]],
            [1, 3 / 8],
        )
        mixed = Mixed(
            parts={
                "size": Real(length=1, lower=2, upper=6),
                "color": Categorical(length=1, options=["a", "b", "c"]),
            }
        )
        self.check(mixed, [[3, 0], [5, 0], [5, 2]], [1 / 4, 3 / 4])

    def test_edges_of_short_permutations(self):
        genes = [[0, 1], [1, 0]]
        self.check(Permutation(length=2), genes, [0], "edges")

    def test_genes(self):
        self.check(
            Permutation(length=4), [[0, 1, 2, 3], [0, 1, 3, 2], [1, 2, 3, 0]], [0.5, 1]
        )
        self.check(Binary(length=2), [[0, 1], [0, 0], [1, 0]], [0.5, 1])
        self.check(
            Categorical(length=2, options=["a", "b", "c"]),
            [[0, 1], [2, 1], [1, 0]],
            [0.5, 1],
        )
        self.check(
            Integer(length=2, lower=0, upper=[4, 10]),
            [[0, 0], [1, 0], [4, 10]],
            [1 / 8, 1],
        )
        self.check(
            Real(length=2, lower=[0, 1], upper=[2, 1]),
            [[0, 1], [1, 1], [2, 1]],
            [0.25, 0.5],
        )

    def test_genes_of_mixed_encoding(self):
        encoding = Mixed(
            parts={
                "size": Real(length=1, lower=0, upper=10),
                "shop": Categorical(length=1, options=["a", "b", "c"]),
            }
        )
        self.check(encoding, [[0.0, 0.0], [5.0, 0.0], [5.0, 2.0]], [0.25, 0.75])


class TestSurvivors(TestCase):
    def test_same_result_as_the_definition(self):
        generator = np.random.default_rng(0)
        for length, size, elite, neighbours in [
            (3, 10, 4, 5),
            (10, 10, 1, 1),
            (8, 6, 6, 3),
            (8, 5, 9, 9),
            (8, 25, 4, 5),
        ]:
            with self.subTest(length=length, size=size, elite=elite):
                encoding = Real(length=length, lower=0, upper=1)
                genes = generator.integers(0, 4, (25, length)) / 4
                replacement = Diversity(elite=elite, neighbours=neighbours)
                result = get_survivors(genes, size, encoding, replacement)
                expected = get_expected_survivors(
                    get_distances(genes, encoding, "genes").tolist(),
                    size,
                    min(elite, size),
                    min(neighbours, size),
                )
                self.assertEqual(result.tolist(), expected)

    def test_similar_individuals_are_removed(self):
        genes = np.array([[0.0], [0.01], [0.02], [0.03], [0.9], [1.0]])
        encoding = Real(length=1, lower=0, upper=1)
        replacement = Diversity(elite=1, neighbours=1)
        survivors = get_survivors(genes, 3, encoding, replacement)
        self.assertEqual(survivors[0], 0)
        self.assertIn(4, survivors)


class TestDiversityReplacement(TestCase):
    def build(self, evaluator=tour_length, **changes):
        config = build_config(
            **{
                "seed": 1,
                "encoding": "permutation",
                "length": 15,
                "crossover": "ox",
                "replacement": Diversity(distance="edges"),
                "max_generations": 30,
                **changes,
            }
        )
        return Population(config, evaluator)

    def test_best_individuals_survive(self):
        population = self.build()
        population.run()
        best = [record["best_fitness"] for record in population.history]
        self.assertEqual(best, sorted(best, reverse=True))
        self.assertIn(population.best, population.population)
        self.assertEqual(len(population.population), population.population_size)

    def test_population_is_more_diverse(self):
        diversity = []
        for replacement in ["elitist", Diversity(distance="edges")]:
            population = self.build(replacement=replacement)
            population.run()
            genes = np.array([ind.genes for ind in population.population])
            distances = get_distances(genes, population.config.encoding, "edges")
            diversity.append(distances.mean())
        self.assertGreater(diversity[1], 1.5 * diversity[0])

    def test_encodings(self):
        for encoding in ["real", "integer", "binary"]:
            for objective in ["min", "max"]:
                with self.subTest(encoding=encoding, objective=objective):
                    sign = 1 if objective == "min" else -1
                    population = self.build(
                        lambda x: sign * float(x @ x),
                        encoding=encoding,
                        crossover="mask",
                        objective=objective,
                        replacement="diversity",
                    )
                    population.run()
                    first, last = population.history[0], population.history[-1]
                    self.assertLess(
                        sign * last["best_fitness"], sign * first["best_fitness"]
                    )

    def test_priorities_and_constraints(self):
        population = self.build(
            lambda x: (int(x[0] > 4), tour_length(x)),
            objective=("min", "min"),
            several_objectives="priority",
        )
        population.run()
        self.assertEqual(population.best.fitness[0], 0)

    def test_backup_and_islands(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "backup.npz"
            population = self.build(max_generations=5)
            population.run()
            population.save(path)
            resumed = Population.load(path, population.config, tour_length)
            for one in [population, resumed]:
                one.continue_running(5)
            self.assertEqual(get_state(resumed), get_state(population))
        islands = Islands(
            population.config,
            tour_length,
            number=2,
            changes=[{}, {"replacement": "elitist"}],
        )
        islands.run()
        self.assertEqual(islands.stop_reason, "max_generations")

    def test_configuration(self):
        values = {
            "objective": "min",
            "encoding": Permutation(length=5),
            "crossover": "ox",
        }
        for replacement in [
            "diversity",
            Diversity,
            Diversity(),
            {"type": "diversity"},
        ]:
            config = GeneticConfig(replacement=replacement, **values)
            self.assertEqual(config.replacement, Diversity())
        for changes in [
            {"replacement": Diversity(distance="edges"), "encoding": Binary(length=5)},
            {"replacement": "diversity", "objective": ("min", "min")},
            {"replacement": {"type": "diversity", "distance": "other"}},
            {"replacement": {"type": "diversity", "elite": 0}},
        ]:
            with self.subTest(**changes):
                if "encoding" in changes:
                    changes["crossover"] = "mask"
                self.assertRaises(ValueError, GeneticConfig, **{**values, **changes})
