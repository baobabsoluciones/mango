import json
import tempfile
from pathlib import Path
from unittest import TestCase

import numpy as np

from mango_genetic.config import (
    Binary,
    Categorical,
    GeneticConfig,
    Integer,
    Mixed,
    Permutation,
    Polynomial,
    Real,
    Uniform,
)
from mango_genetic.individual import Individual
from mango_genetic.population import Islands, Population
from mango_genetic.shared.random_source import RandomSource

SHOPS = ["Madrid", "Paris", "Rome", "Berlin"]
PARTS = {
    "price": Real(length=2, lower=[0, -1], upper=[10, 1]),
    "units": Integer(length=2, lower=5, upper=100),
    "shop": Categorical(length=3, options=SHOPS),
    "open": Binary(length=2),
}
MIXED = Mixed(parts=PARTS)
BEST = {
    "price": [2.5, 0.5],
    "units": [20, 90],
    "shop": ["Rome", "Madrid", "Berlin"],
    "open": [1, 0],
}
TOML = """
objective = "min"
crossover = "mask"

[encoding]
type = "mixed"

[encoding.parts.shop]
type = "categorical"
length = 3
options = ["Madrid", "Paris"]

[encoding.parts.price]
type = "real"
length = 2
lower = 0
upper = 1
"""


def distance_to_best(genes):
    values = MIXED.decode(genes)
    return float(
        np.abs(values["price"] - BEST["price"]).sum()
        + np.abs(values["units"] - BEST["units"]).sum() / 10
        + (values["shop"] != BEST["shop"]).sum()
        + (values["open"] != BEST["open"]).sum()
    )


def build(encoding=MIXED, **changes):
    return GeneticConfig(
        **{
            "objective": "min",
            "encoding": encoding,
            "crossover": "sbx" if encoding is MIXED else "mask",
            "mutation": Uniform(rate=0.5),
            "population_size": 30,
            "max_generations": 30,
            "seed": 1,
            **changes,
        }
    )


def get_genes(population):
    return [ind.genes.tolist() for ind in population.population]


class TestCategorical(TestCase):
    def test_decode_and_encode(self):
        encoding = Categorical(length=3, options=SHOPS)
        self.assertEqual(
            encoding.decode(np.array([0, 3, 3])).tolist(),
            ["Madrid", "Berlin", "Berlin"],
        )
        self.assertEqual(encoding.decode([[0, 1, 2], [3, 0, 1]]).shape, (2, 3))
        self.assertEqual(encoding.encode(["Rome", "Paris", "Rome"]).tolist(), [2, 1, 2])
        self.assertRaises(ValueError, encoding.encode, ["London"])

    def test_the_options_keep_their_type(self):
        for options in [(10, 20, 30), ("a", 2, 3.5, True), (0.5, 1.5), range(4, 7)]:
            with self.subTest(options=options):
                encoding = Categorical(length=1, options=options)
                values = encoding.decode(np.arange(len(options))).tolist()
                self.assertEqual(values, list(options))
                self.assertEqual(
                    [type(value) for value in values],
                    [type(option) for option in options],
                )

    def test_wrong_options_are_rejected(self):
        for options in [[], ["a"], ["a", "a"], [None, "a"]]:
            with self.subTest(options=options):
                self.assertRaises(ValueError, Categorical, length=2, options=options)

    def test_mutation_always_changes_to_any_other_option(self):
        config = build(Categorical(length=1, options=SHOPS))
        source = RandomSource(1)
        for current in range(4):
            values = set()
            for _ in range(100):
                ind = Individual(genes=np.array([current]), config=config)
                ind._mutate_gene(source.python)
                values.add(int(ind.genes[0]))
            self.assertEqual(values, set(range(4)) - {current})

    def test_solution_is_found(self):
        target = [2, 0, 3, 1, 1, 2]
        for crossover in ["mask", "one-split", "two-split"]:
            with self.subTest(crossover=crossover):
                encoding = Categorical(length=6, options=SHOPS)
                config = build(encoding, crossover=crossover)
                population = Population(config, lambda x: int((x != target).sum()))
                population.run()
                self.assertEqual(population.best.genes.tolist(), target)
                self.assertEqual(population.best.genes.dtype.kind, "i")


class TestMixed(TestCase):
    def test_decode_and_encode(self):
        genes = MIXED.encode(BEST)
        self.assertEqual(genes.tolist(), [2.5, 0.5, 20, 90, 2, 0, 3, 1, 0])
        values = MIXED.decode(genes)
        for name, expected in BEST.items():
            self.assertEqual(values[name].tolist(), expected)
        self.assertEqual(values["units"].dtype.kind, "i")
        batch = MIXED.decode(np.array([genes, genes]))
        self.assertEqual(batch["shop"].shape, (2, 3))

    def test_the_decoded_values_are_copies(self):
        genes = MIXED.encode(BEST)
        MIXED.decode(genes)["price"][0] = 9
        self.assertEqual(genes[0], 2.5)

    def test_wrong_values_can_not_be_encoded(self):
        for changes in [{"units": [1]}, {"other": [1]}, {"shop": ["x"] * 3}]:
            with self.subTest(**changes):
                self.assertRaises(ValueError, MIXED.encode, {**BEST, **changes})
        self.assertRaises(ValueError, MIXED.encode, {"price": [1, 1]})

    def test_every_gene_is_valid_for_its_type(self):
        for crossover in ["mask", "one-split", "two-split"] + [
            "linear",
            "flat",
            "blend",
            "sbx",
        ]:
            for mutation in [Uniform(rate=0.7), Polynomial(rate=0.7)]:
                with self.subTest(crossover=crossover, mutation=mutation.type):
                    evaluated = []

                    def evaluate(genes):
                        evaluated.append(genes.copy())
                        return distance_to_best(genes)

                    config = build(crossover=crossover, mutation=mutation)
                    population = Population(config, evaluate)
                    population.run()
                    genes = np.array(evaluated)
                    lower, upper = MIXED.bounds
                    self.assertTrue(np.all((genes >= lower) & (genes <= upper)))
                    discrete = genes[:, 2:]
                    np.testing.assert_array_equal(discrete, np.round(discrete))
                    self.assertTrue(np.any(genes[:, :2] != np.round(genes[:, :2])))
                    self.assertLess(
                        population.best.fitness, population.history[0]["best_fitness"]
                    )

    def test_discrete_genes_are_inherited_from_the_parents(self):
        config = build(mutation=Uniform(rate=0), offspring_size=200)
        population = Population(config, distance_to_best)
        population.init_population()
        population.update_population()
        population.selection()
        population.crossover()
        mixed = 0
        for ind in population.offspring:
            parents = np.array([parent.genes[2:] for parent in ind.parents])
            self.assertTrue(np.all((parents == ind.genes[2:]).any(axis=0)))
            mixed += not (parents == ind.genes[2:]).all(axis=1).any()
        self.assertGreater(mixed, 100)

    def test_all_the_values_are_used(self):
        source = RandomSource(1)
        genes = np.array(
            [
                Individual.create_random_individual(i, build(), source).genes
                for i in range(2000)
            ]
        )
        for position, number in [(2, 96), (3, 96), (4, 4), (6, 4), (7, 2)]:
            self.assertEqual(len(np.unique(genes[:, position])), number)

    def test_initial_solutions(self):
        population = Population(build(), distance_to_best, [MIXED.encode(BEST)])
        population.run()
        self.assertEqual(population.best.fitness, 0)
        for position, value in [(2, 20.5), (4, 4), (0, 11)]:
            with self.subTest(position=position):
                wrong = MIXED.encode(BEST)
                wrong[position] = value
                self.assertRaises(
                    ValueError, Population, build(), distance_to_best, [wrong]
                )

    def test_custom_operators_have_to_return_valid_genes(self):
        config = build(repair=lambda genes: genes + 0.5)
        self.assertRaises(ValueError, Population(config, distance_to_best).run)

    def test_backup(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "backup.npz"
            Population(build(max_generations=10, backup=path), distance_to_best).run()
            resumed = Population.load(path, build(), distance_to_best)
            resumed.run()
            expected = Population(build(), distance_to_best)
            expected.run()
            self.assertEqual(get_genes(resumed), get_genes(expected))
            other = Mixed(parts=dict(reversed(PARTS.items())))
            self.assertRaises(
                ValueError, Population.load, path, build(other), distance_to_best
            )

    def test_islands_in_several_processes(self):
        results = []
        for workers in [1, 2]:
            islands = Islands(build(workers=workers), distance_to_best, number=2)
            islands.run()
            results.append([get_genes(island) for island in islands.populations])
        self.assertEqual(*results)

    def test_equality(self):
        same = Mixed(parts=json.loads(MIXED.model_dump_json())["parts"])
        self.assertEqual(same.bounds[0].tolist(), MIXED.bounds[0].tolist())
        self.assertEqual(same, MIXED)
        self.assertEqual(hash(same), hash(MIXED))
        self.assertNotEqual(Mixed(parts=dict(reversed(PARTS.items()))), MIXED)

    def test_toml(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.toml"
            path.write_text(TOML)
            config = GeneticConfig.from_toml(path)
        self.assertEqual(list(config.encoding.parts), ["shop", "price"])
        self.assertEqual(config.encoding.length, 5)
        self.assertEqual(config.mutation, Uniform())

    def test_wrong_configurations_are_rejected(self):
        for name, parts in [
            ("empty", {}),
            ("permutation", {"a": Permutation(length=3)}),
            ("mixed", {"a": MIXED}),
        ]:
            with self.subTest(name):
                self.assertRaises(ValueError, Mixed, parts=parts)
        for changes in [
            {"crossover": "gaussian"},
            {"crossover": "ox"},
            {"mutation": "flip"},
            {"mutation": "swap"},
        ]:
            with self.subTest(**changes):
                self.assertRaises(ValueError, build, **changes)
