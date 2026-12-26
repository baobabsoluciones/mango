import tempfile
from pathlib import Path
from unittest import TestCase

import numpy as np

from mango_genetic.config import AutoCrossover, AutoMutation
from mango_genetic.population import Islands, Population
from mango_genetic.shared.operator_chooser import OperatorChooser
from mango_genetic.shared.random_source import RandomSource
from mango_genetic.tests.test_operators import build_config

SIZE = 15
POINTS = np.random.RandomState(1).random_sample((SIZE, 2))
DISTANCES = np.hypot(*(POINTS[:, None] - POINTS[None]).transpose(2, 0, 1))


def route_length(genes):
    return float(DISTANCES[genes, np.roll(genes, -1)].sum())


def build(**changes):
    return build_config(
        **{
            "encoding": "permutation",
            "length": SIZE,
            "crossover": "auto",
            "mutation": AutoMutation(rate=0.5),
            "seed": 1,
            **changes,
        }
    )


def run_population(evaluator=route_length, **changes):
    population = Population(build(**changes), evaluator)
    population.run()
    return population


def get_genes(population):
    return [ind.genes.tolist() for ind in population.population]


class TestOperatorChooser(TestCase):
    def test_the_best_operator_is_used_more(self):
        chooser = OperatorChooser(["a", "b", "c"])
        for share in chooser.shares.values():
            self.assertAlmostEqual(share, 1 / 3)
        for _ in range(100):
            chooser.update(["a", "a", "b", "c", None], [0, 2, 0, 0, 100])
        shares = chooser.shares
        self.assertAlmostEqual(shares["a"], 0.9 + 0.1 / 3, places=3)
        self.assertAlmostEqual(shares["b"], 0.1 / 3, places=3)
        self.assertAlmostEqual(sum(shares.values()), 1)
        names = chooser.choose(RandomSource(1), 2000)
        self.assertAlmostEqual(names.count("a") / 2000, shares["a"], delta=0.03)

    def test_known_update(self):
        chooser = OperatorChooser(["a", "b"])
        chooser.update(["a", "b", "b"], [3, 2, 0])
        state = chooser.get_state()
        self.assertAlmostEqual(state["a"], 0.5 + 0.1 * (0.75 - 0.5))
        self.assertAlmostEqual(state["b"], 0.5 + 0.1 * (0.25 - 0.5))

    def test_the_scale_of_the_fitness_does_not_matter(self):
        choosers = [OperatorChooser(["a", "b"]) for _ in range(2)]
        for chooser, scale in zip(choosers, [1, 1e6]):
            chooser.update(["a", "b"], [1 * scale, 3 * scale])
        for name in "ab":
            self.assertAlmostEqual(*[chooser.shares[name] for chooser in choosers])

    def test_nothing_changes_without_information(self):
        chooser = OperatorChooser(["a", "b"])
        chooser.update(["a", "b"], [1, 3])
        before = chooser.shares
        for used, improvements in [(["a", "b"], [0, 0]), ([None], [1]), ([], [])]:
            chooser.update(used, improvements)
            self.assertEqual(chooser.shares, before)
        chooser.update(["a"], [5])
        for name, share in chooser.shares.items():
            self.assertAlmostEqual(share, before[name])


class TestAutoOperators(TestCase):
    def test_operators_of_routes_are_learned(self):
        population = run_population(population_size=60, max_generations=60)
        shares = population.history[-1]["mutation_shares"]
        self.assertEqual(max(shares, key=shares.get), "inversion")

    def test_shares_are_in_the_history_only_if_they_are_used(self):
        for changes, expected in [
            ({}, {"crossover_shares", "mutation_shares"}),
            ({"crossover": "ox"}, {"mutation_shares"}),
            ({"mutation": "swap"}, {"crossover_shares"}),
            ({"crossover": "ox", "mutation": "swap"}, set()),
        ]:
            with self.subTest(**changes):
                for record in run_population(**changes).history:
                    names = {name for name in record if name.endswith("shares")}
                    self.assertEqual(names, expected)
                    for name in names:
                        self.assertAlmostEqual(sum(record[name].values()), 1)

    def test_only_the_chosen_operators_are_used(self):
        population = run_population(
            crossover=AutoCrossover(operators=("ox", "uobx")),
            mutation=AutoMutation(operators=("swap", "insertion"), rate=0.5),
        )
        record = population.history[-1]
        self.assertEqual(set(record["crossover_shares"]), {"ox", "uobx"})
        self.assertEqual(set(record["mutation_shares"]), {"swap", "insertion"})
        used = {ind.crossover_type for ind in population.population}
        self.assertLessEqual(used, {"ox", "uobx", None})

    def test_children_without_mutation_do_not_count(self):
        population = run_population(mutation=AutoMutation(rate=0))
        shares = population.history[-1]["mutation_shares"]
        self.assertEqual(len(set(shares.values())), 1)
        shares = population.history[-1]["crossover_shares"]
        self.assertGreater(len(set(shares.values())), 1)

    def test_same_result_when_maximizing(self):
        first = run_population()
        second = run_population(lambda x: -route_length(x), objective="max")
        self.assertEqual(get_genes(first), get_genes(second))

    def test_odd_number_of_children(self):
        population = run_population(offspring_size=7, max_generations=5)
        self.assertLessEqual(population.history[-1]["evaluations"], 20 + 7 * 5)

    def test_same_result_after_resuming(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "backup.npz"
            run_population(max_generations=8, backup=path)
            resumed = Population.load(path, build(), route_length)
            resumed.run()
            expected = run_population()
            self.assertEqual(get_genes(resumed), get_genes(expected))
            self.assertEqual(
                resumed.history[-1]["crossover_shares"],
                expected.history[-1]["crossover_shares"],
            )
            other = Population.load(path, build(crossover="ox"), route_length)
            other.run()
            self.assertEqual(other.stop_reason, "max_generations")

    def test_islands_in_several_processes(self):
        results = []
        for workers in [1, 2]:
            islands = Islands(build(workers=workers), route_length, number=2)
            islands.run()
            results.append([get_genes(island) for island in islands.populations])
        self.assertEqual(*results)

    def test_wrong_configurations_are_rejected(self):
        objectives = ("min", "min")
        self.assertRaises(ValueError, build, objective=objectives, mutation="swap")
        self.assertRaises(ValueError, build, objective=objectives, crossover="ox")
        for names in [["ox"], ["ox", "ox"], ["ox", "mask"]]:
            with self.subTest(names=names):
                self.assertRaises(ValueError, AutoCrossover, operators=names)
