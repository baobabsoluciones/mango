import tempfile
from itertools import product
from pathlib import Path
from unittest import TestCase

import numpy as np

from mango_genetic.population import Islands, Population
from mango_genetic.shared.pareto import HypervolumeTracker, get_hypervolume
from mango_genetic.tests.test_multiobjective import (
    BINARY,
    AtLeastThree,
    CostAndQuality,
    get_fitness,
    get_known_front,
    run_population,
    zdt1,
)
from mango_genetic.tests.test_operators import build_config, sphere

CONTINUOUS = {
    "objective": ("min", "min"),
    "crossover": "blend",
    "lower": 0,
    "upper": 1,
}


def count_cells(points, reference_point):
    cells = product(*(range(value) for value in reference_point))
    return sum(
        any(all(p <= c for p, c in zip(point, cell)) for point in points)
        for cell in cells
    )


def with_constant_objectives(number):
    def evaluate(genes):
        return (*zdt1(genes), *[1.0] * (number - 2))

    return evaluate


class TestHypervolume(TestCase):
    def test_known_values(self):
        for points, reference_point, expected in [
            ([[1, 3], [2, 2], [3, 1]], [4, 4], 6),
            ([[1, 2, 3]], [4, 4, 4], 6),
            ([[1, 1, 0], [0, 1, 1], [1, 0, 1]], [2, 2, 2], 4),
            ([[1, 1], [1, 1], [2, 2]], [3, 3], 4),
            ([[1, 1], [0, 3], [5, -5]], [3, 3], 4),
            ([[3, 0]], [3, 3], 0),
            (np.empty((0, 2)), [3, 3], 0),
            ([[-np.inf, 0], [1, 1]], [3, 3], 4),
        ]:
            with self.subTest(points=points):
                self.assertAlmostEqual(
                    get_hypervolume(np.array(points), np.array(reference_point)),
                    expected,
                )

    def test_known_front(self):
        for number in [100, 2000]:
            first = (np.arange(number) + 1) / number
            front = np.column_stack((first, 1 - np.sqrt(first)))
            error = 2 / 3 - get_hypervolume(front, np.array([1, 1]))
            self.assertGreater(error, 0)
            self.assertLess(error, 1.5 / number)

    def test_sphere_front_with_three_objectives(self):
        angles = np.linspace(0, np.pi / 2, 40)
        front = np.array(
            [
                [np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)]
                for a, b in product(angles, repeat=2)
            ]
        )
        volume = get_hypervolume(front, np.ones(3))
        self.assertAlmostEqual(volume, 1 - np.pi / 6, delta=0.03)

    def test_random_values_match_the_number_of_dominated_cells(self):
        random = np.random.RandomState(1)
        for number in [2, 3, 4, 5]:
            reference_point = np.full(number, 6)
            for size in [1, 5, 15]:
                points = random.randint(0, 7, (size, number))
                with self.subTest(objectives=number, size=size):
                    self.assertAlmostEqual(
                        get_hypervolume(points, reference_point),
                        count_cells(points.tolist(), reference_point),
                    )


class TestProgress(TestCase):
    def test_progress_without_feasible_solutions(self):
        tracker = HypervolumeTracker(build_config(objective=("min", "max")))
        for hypervolume, violation, expected in [
            (None, 5, True),
            (None, 5, False),
            (None, 3, True),
            (None, 4, False),
            (None, 3, False),
            (0.0, 0, True),
            (0.0, 0, False),
            (1.0, 0, True),
            (1.0, 0, False),
            (0.5, 0, False),
            (1.5, 0, True),
        ]:
            with self.subTest(hypervolume=hypervolume, violation=violation):
                self.assertIs(tracker.is_better(hypervolume, violation), expected)

    def test_reference_point_of_several_islands(self):
        tracker = HypervolumeTracker(build_config(objective=("min", "max")))
        tracker.join_reference_points([None])
        self.assertIsNone(tracker.reference_point)
        tracker.join_reference_points([(1.0, 5.0), None, (3.0, 7.0)])
        self.assertEqual(tracker.reference_point, (3.0, 5.0))
        tracker.join_reference_points([(9.0, 1.0)])
        self.assertEqual(tracker.reference_point, (3.0, 5.0))

    def test_hypervolume_of_a_known_front(self):
        population = run_population(
            CostAndQuality(), reference_point=(80, -10), **BINARY
        )
        front = np.array(get_known_front()) * [1, -1]
        self.assertEqual(population.reference_point, (80, -10))
        self.assertAlmostEqual(
            population.history[-1]["hypervolume"],
            count_cells((front + [0, 60]).tolist(), (80, 70)),
        )

    def test_reference_point_is_worse_than_the_first_population(self):
        population = run_population(CostAndQuality(), max_generations=0, **BINARY)
        costs, qualities = np.array(get_fitness(population.population)).T
        cost, quality = population.reference_point
        self.assertAlmostEqual(cost, costs.max() + 0.1 * np.ptp(costs))
        self.assertAlmostEqual(quality, qualities.min() - 0.1 * np.ptp(qualities))
        population.continue_running(10)
        self.assertEqual(population.reference_point, (cost, quality))
        values = [record["hypervolume"] for record in population.history]
        self.assertGreater(values[-1], values[0])

    def test_reference_point_with_equal_and_infinite_values(self):
        def evaluate(genes):
            return genes[0], 5.0 if genes[1] > 0.5 else np.inf

        population = run_population(evaluate, max_generations=1, **CONTINUOUS)
        self.assertTrue(np.isfinite(population.reference_point).all())
        self.assertEqual(population.reference_point[1], 6)
        self.assertGreater(population.history[-1]["hypervolume"], 0)

    def test_infeasible_solutions_do_not_count(self):
        solutions = [x for x in product([0, 1], repeat=8) if sum(x) < 3]
        population = Population(
            build_config(
                seed=1, objective=("min", "max"), population_size=20, **BINARY
            ),
            AtLeastThree(),
            solutions[:20],
        )
        population.max_generations = 0
        population.run()
        self.assertIsNone(population.reference_point)
        self.assertIsNone(population.history[-1]["hypervolume"])
        population.continue_running(60)
        self.assertGreater(population.history[-1]["hypervolume"], 0)

    def test_many_objectives_are_only_measured_if_needed(self):
        for number, changes, is_measured in [
            (3, {}, True),
            (4, {}, False),
            (4, {"max_stagnation": 5}, True),
            (4, {"reference_point": [2, 20, 2, 2]}, True),
        ]:
            with self.subTest(number=number, **changes):
                population = run_population(
                    with_constant_objectives(number),
                    max_generations=1,
                    **{**CONTINUOUS, "objective": ["min"] * number, **changes},
                )
                value = population.history[-1]["hypervolume"]
                self.assertEqual(value is not None, is_measured)

    def test_one_objective_does_not_have_reference_point(self):
        population = Population(build_config(seed=1), sphere)
        population.run()
        self.assertIsNone(population.reference_point)
        with self.assertRaises(ValueError):
            build_config(reference_point=[1, 2])

    def test_stagnation(self):
        population = run_population(
            zdt1, max_stagnation=20, max_generations=2000, **CONTINUOUS
        )
        self.assertEqual(population.stop_reason, "stagnation")
        self.assertLess(population.generation, 1000)
        values = [record["hypervolume"] for record in population.history]
        before = max(values[:-20])
        self.assertLessEqual(max(values[-20:]), before * 1.0002)
        first, second = np.array(get_fitness(population.pareto_front)).T
        self.assertLess(np.abs(second - 1 + np.sqrt(first)).max(), 0.05)

    def test_stagnation_when_nothing_changes(self):
        population = run_population(
            lambda genes: (1, 1), max_stagnation=7, **CONTINUOUS
        )
        self.assertEqual(population.stop_reason, "stagnation")
        self.assertEqual(len(population.history), 1 + 7)

    def test_backup_keeps_the_progress(self):
        changes = {"max_stagnation": 15, "max_generations": 1000, **CONTINUOUS}
        expected = run_population(zdt1, **changes)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "backup.npz"
            config = run_population(zdt1, **{**changes, "max_generations": 12}).config
            config = config.model_copy(update={"max_generations": 1000})
            stop_at = len(expected.history) - 8

            def cancel(population):
                if len(population.history) == stop_at:
                    population.save(path)
                    population.cancel()

            Population(config.model_copy(update={"on_generation": cancel}), zdt1).run()
            resumed = Population.load(path, config, zdt1)
            self.assertEqual(resumed.reference_point, expected.reference_point)
            resumed.run()
            self.assertEqual(resumed.stop_reason, "stagnation")
            self.assertEqual(
                [record["hypervolume"] for record in resumed.history],
                [record["hypervolume"] for record in expected.history],
            )
            other = Population.load(
                path, config.model_copy(update={"reference_point": (5, 50)}), zdt1
            )
            self.assertEqual(other.reference_point, (5, 50))
            other.run()
            self.assertEqual(other.stop_reason, "stagnation")


class TestIslandsProgress(TestCase):
    def test_hypervolume_of_all_the_islands(self):
        for workers in [1, 2]:
            with self.subTest(workers=workers):
                config = build_config(
                    seed=1, max_generations=20, workers=workers, **CONTINUOUS
                )
                islands = Islands(config, zdt1, number=3, interval=5)
                self.assertIsNone(islands.reference_point)
                islands.run()
                points = [island.reference_point for island in islands.populations]
                self.assertEqual(islands.reference_point, tuple(np.max(points, axis=0)))
                self.assertAlmostEqual(
                    islands.history[-1]["hypervolume"],
                    get_hypervolume(
                        np.array(get_fitness(islands.pareto_front)),
                        np.array(islands.reference_point),
                    ),
                )

    def test_stagnation(self):
        config = build_config(
            seed=1, max_generations=2000, max_stagnation=30, **CONTINUOUS
        )
        islands = Islands(config, zdt1, number=3, interval=10)
        with self.assertLogs("mango_genetic", "INFO"):
            islands.run()
        self.assertEqual(islands.stop_reason, "stagnation")
        self.assertLess(islands.generation, 1000)
