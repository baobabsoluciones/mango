"""This file contains the constants used to validate the configuration parameters for the config"""

INDIVIDUAL_ENCODINGS = ["real", "binary", "integer", "permutation"]
SELECTION_METHODS = ["roulette", "tournament", "rank", "random", "elitism", "order"]
CROSSOVER_METHODS = [
    "mask",
    "blend",
    "one-split",
    "two-split",
    "linear",
    "flat",
    "gaussian",
    "sbx",
    "ox",
    "pmx",
]

PERMUTATION_CROSSOVER_METHODS = ["ox", "pmx"]

REAL_MUTATION_METHODS = ["uniform", "polynomial"]

PERMUTATION_MUTATION_METHODS = ["swap", "insertion", "inversion"]

MUTATION_CONTROL_METHODS = ["static", "adaptative", "gene-based", "population-based"]

MULTIOBJECTIVE_SELECTION_METHODS = ["tournament", "rank", "random", "elitism", "order"]

REPLACEMENT_METHODS = [
    "elitist",
    "elitist-stochastic",
    "random",
    "only-offspring",
]
