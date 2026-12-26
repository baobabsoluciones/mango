import pickle
import tempfile
from pathlib import Path
from unittest import TestCase

import numpy as np

from mango_genetic.config import (
    LSHADE,
    OX,
    SBX,
    AdaptivePenalty,
    Binary,
    Blend,
    Categorical,
    CustomCrossover,
    CustomMutation,
    Diversity,
    Elitism,
    Flip,
    Gaussian,
    GeneticConfig,
    Integer,
    Inversion,
    LocalSearch,
    Mask,
    Mixed,
    OneSplit,
    Permutation,
    Polynomial,
    Rank,
    Real,
    Roulette,
    Swap,
    Tournament,
    TwoSplit,
    Uniform,
)
from mango_genetic.population import Population
from mango_genetic.tests.test_operators import sphere

REAL = Real(length=4, lower=-5, upper=5)
TOML = """
objective = ["min", "max"]
crossover = "mask"
population_size = 30
time_limit = 1.5

[encoding]
type = "real"
length = 3
lower = [0, 0, -1]
upper = 5

[mutation]
type = "polynomial"
eta = 10
rate = "gene-based"
"""


def build(**changes):
    return GeneticConfig(
        **{"objective": "min", "encoding": REAL, "crossover": "mask", **changes}
    )


def combine(first, second, random):
    return first


def change(genes, random):
    return genes


class TestGeneticConfig(TestCase):
    def test_defaults(self):
        config = build()
        for name, expected in {
            "selection": Tournament(size=2),
            "mutation": Uniform(rate=0.1),
            "replacement": "elitist",
            "population_size": 100,
            "number_of_children": 100,
            "max_generations": 500,
            "avoid_duplicates": True,
            "cache_size": 10_000,
            "workers": 1,
            "seed": None,
            "local_search": None,
            "is_multiobjective": False,
        }.items():
            with self.subTest(parameter=name):
                self.assertEqual(getattr(config, name), expected)

    def test_duplicates_are_only_allowed_by_default_with_only_offspring(self):
        for replacement, expected in [
            ("elitist", True),
            ("elitist-stochastic", True),
            ("random", True),
            ("only-offspring", False),
        ]:
            with self.subTest(replacement=replacement):
                config = build(replacement=replacement)
                self.assertEqual(config.avoid_duplicates, expected)
                self.assertFalse(
                    build(
                        replacement=replacement, avoid_duplicates=False
                    ).avoid_duplicates
                )

    def test_default_mutation_depends_on_the_encoding(self):
        for encoding, crossover, expected in [
            (REAL, "mask", Uniform()),
            (Integer(length=4, lower=0, upper=9), "mask", Uniform()),
            (Binary(length=4), "mask", Flip()),
            (Permutation(length=4), "ox", Inversion()),
            ({"type": "permutation", "length": 4}, "ox", Inversion()),
        ]:
            with self.subTest(encoding=encoding):
                config = build(encoding=encoding, crossover=crossover)
                self.assertEqual(config.mutation, expected)

    def test_shorter_ways_to_choose_an_operator(self):
        for name, values, expected in [
            ("crossover", ["sbx", SBX, SBX(), {"type": "sbx"}], SBX(eta=15)),
            ("mutation", ["polynomial", Polynomial], Polynomial(eta=20, rate=0.1)),
            ("selection", ["rank", Rank], Rank(pressure=2)),
            ("crossover", [combine], CustomCrossover(function=combine)),
            ("mutation", [change], CustomMutation(function=change)),
            ("local_search", [np.sort], LocalSearch(function=np.sort)),
        ]:
            for value in values:
                with self.subTest(parameter=name, value=value):
                    self.assertEqual(getattr(build(**{name: value}), name), expected)

    def test_missing_parameters_are_rejected(self):
        self.assertRaises(ValueError, GeneticConfig, objective="min", encoding=REAL)
        self.assertRaises(ValueError, GeneticConfig, objective="min", crossover="mask")
        self.assertRaises(ValueError, GeneticConfig, encoding=REAL, crossover="mask")

    def test_wrong_values_are_rejected(self):
        for changes in [
            {"objective": "minimum"},
            {"objective": ["min"]},
            {"crossover": "other"},
            {"crossover": "polynomial"},
            {"mutation": "sbx"},
            {"replacement": "other"},
            {"population_size": 1},
            {"offspring_size": 0},
            {"max_generations": -1},
            {"time_limit": 0},
            {"workers": 0},
            {"seed": -1},
            {"seed": 2**32},
            {"max_stagnation": 0},
            {"repair": 3},
            {"generations": 10},
        ]:
            with self.subTest(**changes):
                with self.assertRaises(ValueError) as context:
                    build(**changes)
                self.assertIn(list(changes)[0], str(context.exception))

    def test_limit_values_are_accepted(self):
        for changes in [
            {"population_size": 2},
            {"offspring_size": 1},
            {"max_generations": 0},
            {"max_stagnation": 1},
            {"seed": 0},
            {"seed": 2**32 - 1},
        ]:
            with self.subTest(**changes):
                build(**changes)

    def test_wrong_parameters_of_the_operators_are_rejected(self):
        for operator, params in [
            (SBX, {"eta": -1}),
            (Blend, {"expansion": -0.1}),
            (Gaussian, {"sigma_eta": -0.1}),
            (Gaussian, {"sigma_xi": -0.1}),
            (Elitism, {"size": 0}),
            (Rank, {"pressure": 2.5}),
            (Uniform, {"rate": 1.1}),
            (Uniform, {"rate": -0.1}),
            (Uniform, {"rate": "adaptative"}),
            (Uniform, {"adapt_every": 0}),
            (Mask, {"rate": 0.5}),
            (CustomCrossover, {}),
        ]:
            with self.subTest(operator=operator.__name__, **params):
                self.assertRaises(ValueError, operator, **params)

    def test_incompatible_parameters_are_rejected(self):
        both = ("min", "max")
        permutation = Permutation(length=4)
        for expected, changes in [
            ("encoding", {"crossover": OX()}),
            ("encoding", {"encoding": permutation}),
            ("encoding", {"encoding": Binary(length=4), "crossover": SBX()}),
            ("encoding", {"mutation": Swap()}),
            ("encoding", {"mutation": Flip()}),
            ("2 genes", {"encoding": Binary(length=1), "crossover": OneSplit()}),
            ("3 genes", {"encoding": Binary(length=2), "crossover": TwoSplit()}),
            ("population_size", {"selection": Tournament(size=101)}),
            ("offspring_size", {"replacement": "only-offspring", "offspring_size": 9}),
            (
                "avoid_duplicates",
                {"replacement": "only-offspring", "avoid_duplicates": True},
            ),
            ("roulette", {"objective": both, "selection": Roulette()}),
            ("replacement", {"objective": both, "replacement": "random"}),
            ("adapt_every", {"objective": both, "mutation": Uniform(adapt_every=5)}),
            ("target_fitness", {"objective": both, "target_fitness": 5}),
        ]:
            with self.subTest(**changes):
                with self.assertRaises(ValueError) as context:
                    build(**changes)
                self.assertIn(expected, str(context.exception))

    def test_it_can_not_be_changed(self):
        config = build()
        with self.assertRaises(ValueError):
            config.population_size = 10
        with self.assertRaises(ValueError):
            config.crossover = SBX()

    def test_copies_are_equal(self):
        for lower in [-5, np.arange(4)]:
            with self.subTest(lower=lower):
                encoding = Real(length=4, lower=lower, upper=10)
                config = build(encoding=encoding, crossover=Gaussian())
                encoding.bounds
                self.assertEqual(pickle.loads(pickle.dumps(config)), config)
                self.assertNotEqual(build(encoding=encoding), config)


class TestEncodings(TestCase):
    def test_bounds(self):
        for lower, upper in [
            (0, 5),
            ([0, 1, 2], 5),
            (np.zeros(3), np.array([1, 2, 3])),
            (0, (3, 4, 5)),
        ]:
            with self.subTest(lower=lower, upper=upper):
                bounds = Real(length=3, lower=lower, upper=upper).bounds
                np.testing.assert_array_equal(bounds[0], lower)
                np.testing.assert_array_equal(bounds[1], upper)

    def test_encodings_can_not_be_changed(self):
        encoding = Real(length=3, lower=[0, 1, 2], upper=5)
        with self.assertRaises(ValueError):
            encoding.length = 4
        with self.assertRaises(ValueError):
            encoding.bounds[0][0] = -10

    def test_equality(self):
        encoding = Real(length=3, lower=0, upper=5)
        self.assertEqual(encoding, Real(length=3, lower=0, upper=5))
        self.assertEqual(hash(encoding), hash(Real(length=3, lower=0, upper=5)))
        self.assertNotEqual(encoding, Real(length=3, lower=0, upper=6))
        self.assertNotEqual(encoding, Integer(length=3, lower=0, upper=5))

    def test_wrong_encodings_are_rejected(self):
        for encoding, params in [
            (Real, {"length": 0, "lower": 0, "upper": 1}),
            (Real, {"length": 3}),
            (Real, {"length": 3, "lower": 2, "upper": 1}),
            (Real, {"length": 3, "lower": [0, 0], "upper": 1}),
            (Real, {"length": 3, "lower": float("nan"), "upper": 1}),
            (Real, {"length": 3, "lower": 0, "upper": float("inf")}),
            (Integer, {"length": 3, "lower": 0.5, "upper": 2}),
            (Binary, {"length": 3, "upper": 2}),
            (Permutation, {"length": 3, "lower": 0}),
        ]:
            with self.subTest(encoding=encoding.__name__, **params):
                self.assertRaises(ValueError, encoding, **params)


class TestToml(TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "config.toml"
        self.path.write_text(TOML, encoding="utf-8")

    def test_file_is_equivalent_to_the_objects(self):
        expected = GeneticConfig(
            objective=("min", "max"),
            encoding=Real(length=3, lower=(0, 0, -1), upper=5),
            crossover=Mask(),
            mutation=Polynomial(eta=10, rate="gene-based"),
            population_size=30,
            time_limit=1.5,
        )
        for path in [self.path, str(self.path)]:
            with self.subTest(path=path):
                self.assertEqual(GeneticConfig.from_toml(path), expected)

    def test_parameters_of_the_file_can_be_replaced(self):
        config = GeneticConfig.from_toml(
            self.path, objective="min", mutation=change, seed=1, max_generations=3
        )
        self.assertEqual(config.objective, "min")
        self.assertEqual(config.mutation, CustomMutation(function=change))
        self.assertEqual(config.population_size, 30)
        population = Population(config, sphere)
        population.run()
        self.assertEqual(population.stop_reason, "max_generations")

    def test_wrong_files_are_rejected(self):
        for name, text in [
            ("not toml", "[main\n"),
            ("unknown parameter", "generations = 5\n" + TOML),
            ("wrong value", TOML.replace("30", '"many"')),
        ]:
            with self.subTest(name):
                self.path.write_text(text, encoding="utf-8")
                self.assertRaises(ValueError, GeneticConfig.from_toml, self.path)
        missing = self.path.with_name("other.toml")
        self.assertRaises(FileNotFoundError, GeneticConfig.from_toml, missing)


class TestLimits(TestCase):
    def test_lowest_values_are_allowed(self):
        for encoding in [
            Permutation(length=1),
            Categorical(length=1, options=["a", "b"]),
            Mixed(parts={"one": Real(length=1, lower=0, upper=1)}),
        ]:
            with self.subTest(encoding=encoding.type):
                self.assertEqual(encoding.length, 1)
        evolution = LSHADE(
            final_population_size=4, best_share=1, memory_size=1, archive_rate=0
        )
        config = GeneticConfig(
            objective="min", encoding=REAL, algorithm=evolution, population_size=4
        )
        self.assertEqual(config.population_size, 4)
        AdaptivePenalty(feasible_share=(0, 1))

    def test_options_of_different_types(self):
        encoding = Categorical(length=2, options=["a", 1, 2.5])
        decoded = encoding.decode([1, 0]).tolist()
        self.assertEqual(decoded, [1, "a"])
        self.assertIsInstance(decoded[0], int)

    def test_size_of_l_shade_depends_on_the_length(self):
        for length in [1, 7]:
            for encoding in [
                Real(length=length, lower=0, upper=1),
                {"type": "real", "length": length, "lower": 0, "upper": 1},
            ]:
                config = GeneticConfig(
                    objective="min", encoding=encoding, algorithm="l-shade"
                )
                self.assertEqual(config.population_size, 18 * length)
        for length in [0, "many", None]:
            with self.subTest(length=length):
                encoding = {"type": "real", "length": length, "lower": 0, "upper": 1}
                with self.assertRaises(ValueError) as context:
                    GeneticConfig(
                        objective="min", encoding=encoding, algorithm="l-shade"
                    )
                self.assertIn("length", str(context.exception))

    def test_infinite_target_is_rejected(self):
        for target in [np.inf, -np.inf, np.nan]:
            with self.subTest(target=target):
                with self.assertRaises(ValueError):
                    GeneticConfig(
                        objective="min",
                        encoding=REAL,
                        crossover="blend",
                        target_fitness=target,
                    )

    def test_configuration_can_not_change(self):
        for one, name, value in [
            (LSHADE(), "memory_size", 3),
            (Diversity(), "elite", 3),
            (AdaptivePenalty(), "feasible_share", (0, 1)),
        ]:
            with self.subTest(type=one.type):
                with self.assertRaises(ValueError):
                    setattr(one, name, value)
        bounds = Mixed(parts={"one": REAL}).bounds
        for bound in bounds:
            with self.assertRaises(ValueError):
                bound[0] = 3
