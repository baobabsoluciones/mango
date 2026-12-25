import os
import tempfile
import warnings
from random import seed
from unittest import TestCase

import numpy as np

from mango_genetic.config import GeneticBaseConfig
from mango_genetic.individual import Individual
from mango_genetic.population import Population
from mango_genetic.shared.exceptions import ConfigurationError

DEFAULT_SECTIONS = {
    "main": {
        "population_size": 20,
        "max_generations": 20,
        "optimization_objective": "min",
        "selection": "tournament",
        "crossover": "mask",
        "replacement": "elitist",
        "mutation_control": "static",
        "mutation_base_rate": 0.2,
    },
    "individual": {
        "encoding": "real",
        "gene_length": 10,
        "gene_min_value": -5,
        "gene_max_value": 5,
    },
    "selection": {"elitism_size": 5, "tournament_size": 2, "rank_pressure": 2},
    "crossover": {"blend_expansion": 0.5},
    "mutation": {"generation_adaptative": 5},
    "local_search": {},
}


def sphere(genes):
    return float((genes**2).sum())


OPTIONAL_PARAMETERS = {
    "main": [
        "seed",
        "time_limit",
        "max_stagnation",
        "workers",
        "avoid_duplicates",
        "log_interval",
    ],
    "crossover": ["offspring_size", "sbx_eta"],
    "mutation": ["permutation_mutation", "real_mutation", "polynomial_eta"],
    "local_search": ["local_search_size", "local_search_interval"],
}


def build_config(omit=(), **changes):
    """
    Create a configuration from the default sections of this module.

    :param omit: names of the parameters that are left out of the file
    :param changes: values of the parameters that differ from the default sections.
        The optional parameters are left out of the file if they are None
    :return: the configuration
    """
    lines = []
    for section, params in DEFAULT_SECTIONS.items():
        lines.append(f"[{section}]")
        for name, value in params.items():
            if name not in omit:
                lines.append(f"{name} = {changes.get(name, value)}")
        for name in OPTIONAL_PARAMETERS.get(section, []):
            if changes.get(name) is not None:
                lines.append(f"{name} = {changes[name]}")

    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "test.cfg")
        with open(path, "w") as file:
            file.write("\n".join(lines))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return GeneticBaseConfig(path)


def build_individuals(fitness_values, config):
    individuals = []
    for idx, fitness in enumerate(fitness_values):
        individual = Individual.create_random_individual(idx, config)
        individual.fitness = float(fitness)
        individuals.append(individual)
    return np.array(individuals, dtype=Individual)


def build_population(fitness_values, offspring_fitness=(), **changes):
    config = build_config(population_size=len(fitness_values), **changes)
    population = Population(config, sphere)
    population.population = build_individuals(fitness_values, config)
    if len(offspring_fitness) > 0:
        population.offspring = build_individuals(offspring_fitness, config)
    return population


class SeededTestCase(TestCase):
    def setUp(self):
        seed(42)
        np.random.seed(42)


class TestSelection(SeededTestCase):
    def probabilities_from_best_to_worst(self, selection, objective, fitness_values):
        population = build_population(
            fitness_values, selection=selection, optimization_objective=objective
        )
        population.selection()
        fitness = np.array([ind.fitness for ind in population.population])
        order = np.argsort(fitness if objective == "min" else -fitness)
        self.assertAlmostEqual(population.selection_probs.sum(), 1)
        return population.selection_probs[order]

    def test_better_individuals_are_favoured(self):
        for selection in ["elitism", "rank", "order", "roulette", "tournament"]:
            for objective in ["min", "max"]:
                for name, values in {
                    "ascending": np.arange(1, 21),
                    "descending": np.arange(20, 0, -1),
                    "shuffled": np.random.permutation(np.arange(1, 21)),
                }.items():
                    with self.subTest(
                        selection=selection, objective=objective, order=name
                    ):
                        probs = self.probabilities_from_best_to_worst(
                            selection, objective, values
                        )
                        self.assertGreater(probs[:10].sum(), 0.6)

    def test_deterministic_probabilities(self):
        values = np.random.permutation(np.arange(1, 5))
        expected = {
            "rank": [2 / 4, 4 / 12, 2 / 12, 0],
            "order": [4 / 10, 3 / 10, 2 / 10, 1 / 10],
            "roulette": [3 / 6.5, 2 / 6.5, 1 / 6.5, 0.5 / 6.5],
        }
        for selection, probs in expected.items():
            for objective in ["min", "max"]:
                with self.subTest(selection=selection, objective=objective):
                    np.testing.assert_allclose(
                        self.probabilities_from_best_to_worst(
                            selection, objective, values
                        ),
                        probs,
                        atol=1e-12,
                    )

    def test_tournament_individual_with_zero_fitness_can_win(self):
        for objective, values in [("min", range(20)), ("max", range(-19, 1))]:
            with self.subTest(objective=objective):
                probs = self.probabilities_from_best_to_worst(
                    "tournament", objective, np.array(values)
                )
                self.assertGreater(probs[0], 0)

    def test_roulette_with_equal_fitness(self):
        probs = self.probabilities_from_best_to_worst("roulette", "min", np.ones(20))
        np.testing.assert_allclose(probs, 1 / 20)

    def test_tournaments_have_different_individuals(self):
        for tournament_size in [1, 2, 5, 20]:
            with self.subTest(tournament_size=tournament_size):
                population = build_population(
                    range(20), tournament_size=tournament_size
                )
                tournaments = population._draw_tournaments(20000)
                self.assertEqual(tournaments.shape, (20000, tournament_size))
                differences = np.diff(np.sort(tournaments, axis=1), axis=1)
                self.assertTrue(np.all(differences > 0))
                times = np.bincount(tournaments.ravel(), minlength=20)
                expected = 20000 * tournament_size / 20
                np.testing.assert_allclose(times, expected, rtol=0.15)

    def test_invalid_tournament_size_is_rejected(self):
        for tournament_size in [0, 21]:
            with self.subTest(tournament_size=tournament_size):
                config = build_config(tournament_size=tournament_size)
                self.assertRaises(ConfigurationError, Population, config, sphere)

    def test_fitness_that_is_not_finite_is_rejected(self):
        config = build_config(selection="roulette")
        population = Population(config, lambda genes: float("inf") * genes[0])
        with np.errstate(invalid="ignore"):
            self.assertRaises(ValueError, population.run)

    def test_parents_follow_the_selection_probabilities(self):
        population = build_population(range(1, 5), selection="rank")
        population.selection()
        drawn = [population._draw_parent().fitness for _ in range(20000)]
        times = np.array([drawn.count(fitness) for fitness in range(1, 5)])
        np.testing.assert_allclose(times / 20000, [2 / 4, 4 / 12, 2 / 12, 0], atol=0.02)

    def test_elitism_size_bigger_than_population(self):
        population = build_population(
            range(1, 6), selection="elitism", elitism_size=100
        )
        population.selection()
        np.testing.assert_allclose(population.selection_probs, 1 / 5)


class TestReplacement(SeededTestCase):
    def test_elitist_keeps_the_best_individuals(self):
        for objective, expected in [("min", range(1, 21)), ("max", range(21, 41))]:
            with self.subTest(objective=objective):
                values = np.random.permutation(np.arange(1, 41))
                population = build_population(
                    values[:20], values[20:], optimization_objective=objective
                )
                population.replace()
                survivors = sorted(ind.fitness for ind in population.population)
                self.assertEqual(survivors, list(expected))

    def test_elitist_stochastic_favours_better_individuals(self):
        for objective in ["min", "max"]:
            with self.subTest(objective=objective):
                mean_fitness = []
                for _ in range(50):
                    values = np.random.permutation(np.arange(1, 41))
                    population = build_population(
                        values[:20],
                        values[20:],
                        optimization_objective=objective,
                        replacement="elitist-stochastic",
                    )
                    population.replace()
                    self.assertEqual(len(population.population), 20)
                    mean_fitness.append(
                        np.mean([ind.fitness for ind in population.population])
                    )
                if objective == "min":
                    self.assertLess(np.mean(mean_fitness), 18)
                else:
                    self.assertGreater(np.mean(mean_fitness), 23)

    def test_elitist_stochastic_with_equal_fitness(self):
        population = build_population(
            np.ones(20), np.ones(20), replacement="elitist-stochastic"
        )
        population.replace()
        self.assertEqual(len(population.population), 20)

    def test_only_offspring_keeps_population_size(self):
        for population_size, offspring_size, crossover in [
            (20, None, "linear"),
            (21, None, "mask"),
            (20, 50, "mask"),
        ]:
            for selection in ["tournament", "rank", "order", "roulette", "random"]:
                with self.subTest(
                    population_size=population_size,
                    offspring_size=offspring_size,
                    crossover=crossover,
                    selection=selection,
                ):
                    config = build_config(
                        population_size=population_size,
                        offspring_size=offspring_size,
                        crossover=crossover,
                        selection=selection,
                        replacement="only-offspring",
                        max_generations=5,
                    )
                    population = Population(config, sphere)
                    population.run()
                    self.assertEqual(len(population.population), population_size)

    def test_only_offspring_with_few_offspring_is_rejected(self):
        config = build_config(replacement="only-offspring", offspring_size=10)
        self.assertRaises(ConfigurationError, Population, config, sphere)


class TestAvoidDuplicates(SeededTestCase):
    def test_no_duplicates_in_the_population(self):
        for replacement in ["elitist", "elitist-stochastic", "random"]:
            for encoding, crossover in [
                ("real", "mask"),
                ("integer", "one-split"),
                ("permutation", "ox"),
            ]:
                with self.subTest(replacement=replacement, encoding=encoding):
                    config = build_config(
                        avoid_duplicates=True,
                        replacement=replacement,
                        encoding=encoding,
                        crossover=crossover,
                    )
                    population = Population(
                        config, lambda genes: float(genes @ np.arange(10))
                    )
                    population.run()
                    genes = np.array([ind.genes for ind in population.population])
                    self.assertEqual(genes.shape, (20, 10))
                    self.assertEqual(len(np.unique(genes, axis=0)), 20)

    def test_duplicates_are_kept_by_default(self):
        population = Population(build_config(max_generations=100), sphere)
        population.run()
        genes = np.array([ind.genes for ind in population.population])
        self.assertLess(len(np.unique(genes, axis=0)), 20)

    def test_all_the_offspring_are_duplicates(self):
        population = build_population(range(1, 6), avoid_duplicates=True)
        before = [ind.idx for ind in population.population]
        population.offspring = np.array(
            [ind.copy() for ind in population.population], dtype=Individual
        )
        for ind in population.offspring:
            ind.fitness = 1.0
        population.replace()
        self.assertEqual([ind.idx for ind in population.population], before)

    def test_equal_fitness_does_not_stop_the_run(self):
        for avoid_duplicates, reason in [
            (False, "diversity"),
            (True, "max_generations"),
        ]:
            with self.subTest(avoid_duplicates=avoid_duplicates):
                config = build_config(avoid_duplicates=avoid_duplicates)
                population = Population(config, lambda genes: 1.0)
                population.run()
                self.assertEqual(population.stop_reason, reason)

    def test_only_offspring_is_rejected(self):
        config = build_config(replacement="only-offspring", avoid_duplicates=True)
        self.assertRaises(ConfigurationError, Population, config, sphere)


class TestBest(SeededTestCase):
    def test_best_is_the_best_evaluated_solution(self):
        for replacement in [
            "random",
            "only-offspring",
            "elitist",
            "elitist-stochastic",
        ]:
            for objective, best_of in [("min", min), ("max", max)]:
                with self.subTest(replacement=replacement, objective=objective):
                    for _ in range(10):
                        evaluated = []

                        def evaluate(genes):
                            evaluated.append(sphere(genes))
                            return evaluated[-1]

                        config = build_config(
                            replacement=replacement, optimization_objective=objective
                        )
                        population = Population(config, evaluate)
                        population.run()
                        self.assertEqual(population.best.fitness, best_of(evaluated))

    def test_ancestors_are_not_kept(self):
        population = Population(build_config(replacement="only-offspring"), sphere)
        population.run()
        for individual in population.population:
            self.assertEqual(len(individual.parents_idx), 2)
            for parent in individual.parents or ():
                self.assertIsNone(parent.parents)

    def test_maximizing_is_equivalent_to_minimizing_the_opposite(self):
        for selection in ["elitism", "rank", "order", "tournament"]:
            with self.subTest(selection=selection):
                results = []
                for objective, sign in [("min", 1), ("max", -1)]:
                    seed(7)
                    np.random.seed(7)
                    config = build_config(
                        selection=selection, optimization_objective=objective
                    )
                    population = Population(config, lambda x: sign * sphere(x))
                    population.run()
                    results.append(sign * population.best.fitness)
                self.assertEqual(*results)


class TestCrossover(SeededTestCase):
    def test_offspring_size(self):
        for crossover in [
            "mask",
            "blend",
            "one-split",
            "two-split",
            "linear",
            "flat",
            "gaussian",
        ]:
            for offspring_size, expected in [(None, 20), (7, 7), (50, 50)]:
                with self.subTest(crossover=crossover, offspring_size=offspring_size):
                    config = build_config(
                        crossover=crossover, offspring_size=offspring_size
                    )
                    population = Population(config, sphere)
                    population.init_population()
                    population.update_population()
                    population.selection()
                    population.crossover()
                    self.assertEqual(len(population.offspring), expected)

    def switches_between_parents(self, crossover, gene_length):
        """
        Get the positions where a child changes from one parent to the other.

        :param crossover: name of the crossover
        :param gene_length: number of genes
        :return: set with the cut points of each child
        """
        config = build_config(
            crossover=crossover, gene_length=gene_length, offspring_size=400
        )
        population = Population(config, sphere)
        parents = tuple(
            Individual(genes=np.full(gene_length, value), config=config)
            for value in [0.0, 1.0]
        )
        population._select_parents = lambda: parents
        population.crossover()
        return {
            tuple(np.flatnonzero(np.diff(child.genes)) + 1)
            for child in population.offspring
        }

    def test_one_split_uses_every_cut_point(self):
        for gene_length in [2, 3, 6]:
            with self.subTest(gene_length=gene_length):
                self.assertEqual(
                    self.switches_between_parents("one-split", gene_length),
                    {(cut,) for cut in range(1, gene_length)},
                )

    def test_two_split_uses_every_cut_point(self):
        for gene_length in [3, 6]:
            with self.subTest(gene_length=gene_length):
                self.assertEqual(
                    self.switches_between_parents("two-split", gene_length),
                    {
                        (first, second)
                        for first in range(1, gene_length)
                        for second in range(first + 1, gene_length)
                    },
                )

    def test_split_without_enough_genes_is_rejected(self):
        for crossover, gene_length in [("one-split", 1), ("two-split", 2)]:
            with self.subTest(crossover=crossover):
                config = build_config(crossover=crossover, gene_length=gene_length)
                self.assertRaises(ConfigurationError, Population, config, sphere)

    def test_gaussian_spread_is_proportional_to_the_parents(self):
        gene_length = 20
        for scale in [0.01, 1, 100]:
            with self.subTest(scale=scale):
                config = build_config(
                    crossover="gaussian",
                    gene_length=gene_length,
                    gene_min_value=-1e6,
                    gene_max_value=1e6,
                    offspring_size=2000,
                )
                population = Population(config, sphere)
                genes = [np.random.normal(0, scale, gene_length) for _ in range(3)]
                parents = tuple(Individual(genes=g, config=config) for g in genes)
                population._select_parents = lambda n: parents
                population.crossover()

                line = genes[1] - genes[0]
                unit = line / np.linalg.norm(line)
                to_third = genes[2] - genes[0]
                distance = np.linalg.norm(to_third - np.dot(to_third, unit) * unit)
                children = np.array([child.genes for child in population.offspring])
                children = children - (genes[0] + genes[1]) / 2
                parallel = children @ unit
                orthogonal = children - np.outer(parallel, unit)

                self.assertAlmostEqual(
                    parallel.std() / (np.linalg.norm(line) / 4), 1, delta=0.1
                )
                self.assertAlmostEqual(
                    np.sqrt((orthogonal**2).sum(axis=1).mean())
                    / (distance * 0.35 * np.sqrt((gene_length - 1) / gene_length)),
                    1,
                    delta=0.1,
                )


class TestMutation(SeededTestCase):
    def test_mutation_rate_of_one_finishes(self):
        config = build_config(mutation_base_rate=1)
        for _ in range(20):
            individual = Individual.create_random_individual(0, config)
            original = individual.copy()
            individual.mutate(mutation_prob=1)
            self.assertFalse(np.array_equal(individual.genes, original.genes))

    def test_encodings_keep_valid_genes(self):
        for encoding, low, high in [
            ("binary", 0, 1),
            ("integer", -3, 9),
            ("real", -5, 5),
        ]:
            with self.subTest(encoding=encoding):
                config = build_config(
                    encoding=encoding,
                    gene_min_value=low,
                    gene_max_value=high,
                    mutation_base_rate=0.8,
                )
                population = Population(config, sphere)
                population.run()
                genes = np.array([ind.genes for ind in population.population])
                self.assertTrue(np.all((genes >= low) & (genes <= high)))
                if encoding != "real":
                    np.testing.assert_array_equal(genes, np.round(genes))

    def test_categorical_encoding_is_rejected(self):
        self.assertRaises(ValueError, build_config, encoding="categorical")

    def test_adaptative_rate_follows_the_diversity(self):
        diverse, uniform = np.arange(-9, 11), np.linspace(0.4, 0.6, 20)
        for sign in [1, -1]:
            for before, after, increases in [
                (diverse, uniform, True),
                (uniform, diverse, False),
            ]:
                with self.subTest(sign=sign, increases=increases):
                    population = build_population(
                        sign * before, mutation_control="adaptative"
                    )
                    population._coefficient_variation = (
                        population._calculate_coefficient_variation()
                    )
                    population.population = build_individuals(
                        sign * after, population.config
                    )
                    population.generation = 5
                    population.mutate()
                    self.assertEqual(population._mutation_rate > 0.2, increases)

    def test_adaptative_with_zero_mean_fitness(self):
        population = build_population([-1, 1], mutation_control="adaptative")
        self.assertEqual(population._calculate_coefficient_variation(), float("inf"))
        population = build_population([0, 0], mutation_control="adaptative")
        self.assertEqual(population._calculate_coefficient_variation(), 0)


class TestConfig(TestCase):
    def test_defaults_are_used_when_a_parameter_is_missing(self):
        defaults = {
            "mutation_base_rate": 0.1,
            "elitism_size": 20,
            "tournament_size": 2,
            "rank_pressure": 2.0,
            "blend_expansion": 0.1,
            "generation_adaptative": 10,
        }
        config = build_config(omit=defaults)
        for name, value in defaults.items():
            with self.subTest(parameter=name):
                self.assertEqual(config(name), value)

    def test_offspring_size_defaults_to_population_size(self):
        population = Population(build_config(), sphere)
        self.assertEqual(population._offspring_size, 20)
