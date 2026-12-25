Configuration
--------------

The genetic algorithm (GA) has a helper class that is used to parse `.yml` files to read the configuration that has to be used.

This configuration :class:`GeneticBaseConfig<mango_genetic.config.GeneticBaseConfig>` class can be extended and modified at will.

The parameters that can be modified are divided by sections.

Main section
============

In this section we have the main controls of the genetic algorithm:

- **population_size**: The size of the population that will be used in the GA. It has to be an integer value and it defaults to 100.
- **max_generations**: The maximum number of generations that will be used in the GA. It has to be an integer value and it defaults to 500.
- **optimization_objective**: The objective of the optimization. It can be `max` or `min`. It has to be a string and can only be either `max` or `min`. If there are several objectives, it has one value for each of them, separated by spaces, such as `min max`. See :doc:`usage` for more information.
- **selection**: The selection method that will be used in the GA. It can be any of the following values: `random`, `elitism`, `rank`, `order`, `roulette` or `tournament`.
- **crossover**: The crossover method that will be used in the GA.It can be any of the following values: `one-split`, `two-split`, `mask`, `linear`, `flat`, `blend`, `gaussian` or `sbx`. With the `permutation` encoding it has to be `ox` or `pmx`.
- **replacement**: The replacement method that will be used in the GA. It can be any of the following values: `random`, `only-offspring`, `elitist` or `elitist-stochastic`.
- **mutation_control**: The mutation control method that will be used in the GA. It can be `static`, `gene-based`, `population-based` or `adaptative`.
- **mutation_base_rate**: The base mutation rate that will be used in the GA. It can be any float number between 0 and 1 and it defaults to 0.1.
- **seed**: The seed for the random numbers. It has to be an integer value. With a seed the results can be reproduced, and they do not depend on other code that uses random numbers. If it is not set, or it is negative, the global generators of `random` and `numpy.random` are used.
- **time_limit**: The maximum time in seconds of each run. It has to be a float value. If it is not set, or it is 0, there is no limit.
- **max_stagnation**: The number of generations in a row without improving the best solution after which the GA stops. It has to be an integer value. If it is not set, or it is 0, this condition is not used.
- **avoid_duplicates**: If it is `true`, the offspring with the same genes as another individual are discarded before the replacement. It defaults to `false`, and it can not be used with the replacement `only-offspring`. See :doc:`replacement` for more information.
- **log_interval**: The number of generations between two log messages with the state of the population. It has to be an integer value. If it is not set, or it is 0, only the start and the end are logged. See :doc:`usage` for more information.
- **workers**: The number of processes used to calculate the fitness. It has to be an integer value and it defaults to 1, which means that everything runs in the current process. See :doc:`usage` for more information.

An example of the `.yml` file can be seen following:

.. code-block:: yaml

    [main]
    population_size = 100
    max_generations = 100
    optimization_objective = max
    selection = tournament
    crossover = one-split
    replacement = elitist
    mutation_control = adaptative
    mutation_base_rate = 0.1
    seed = 42
    time_limit = 60
    max_stagnation = 50


Individual section
==================

The section for the individual has the following parameters:

- **encoding**: The encoding that will be used in the GA. It can be `binary`, `integer`, `real` or `permutation`.
- **gene_length**: The length of the genome that will be used in the GA. It has to be an integer value and it defaults to 0.
- **gene_min_value**: The minimum value that a gene can have. It has to be a float value, or a list with one value for each gene.
- **gene_max_value**: The maximum value that a gene can have. It has to be a float value, or a list with one value for each gene.

The parameters **gene_min_value** and **gene_max_value** are not needed with the `permutation` encoding, as its genes are always the values from 0 to **gene_length** - 1.

An example of the `.yml` file can be seen following:

.. code-block:: yaml

    [individual]
    encoding = binary
    gene_length = 10
    gene_min_value = 0.0
    gene_max_value = 1.0

The values of a list are separated by spaces, and can be split in several lines. For example, for three genes with different limits and the same minimum:

.. code-block:: yaml

    [individual]
    encoding = integer
    gene_length = 3
    gene_min_value = 0
    gene_max_value = 5 20 100

To fix the value of a gene, use the same minimum and maximum.


Selection section
=================

The section for the selection has the following parameters:

- **elitism_size**: The size of the elitism that will be used in the GA. It has to be an integer value and it defaults to 20.
- **tournament_size**: The size of the tournament that will be used in the GA. It has to be an integer value and it defaults to 2.
- **rank_pressure**: The rank pressure that will be used in the GA. It has to be a float value between 1 and 2 and defaults to 2.

An example of the `.yml` file can be seen following:

.. code-block:: yaml

    [selection]
    elitism_size = 20
    tournament_size = 2
    rank_pressure = 2.0

Crossover section
=================

The section for the crossover has the following parameters:

- **offspring_size**: The size of the offspring that will be used in the GA. It has to be an integer value and it defaults to the population size.
- **blend_expansion**: The blend expansion that will be used in the GA. It has to be a float value and defaults to 0.1.
- **sbx_eta**: How similar the children of the `sbx` crossover are to their parents. It has to be a float value of 0 or more and defaults to 15. The higher it is, the more similar they are.

An example of the `.yml` file can be seen following:

.. code-block:: yaml

    [crossover]
    offspring_size = 100
    blend_expansion = 0.5

Mutation section
================

The section for the mutation has the following parameters:

- **generation_adaptative**: The generation adaptative that will be used in the GA. It has to be an integer value and it defaults to 10.
- **permutation_mutation**: How the genes are mutated with the `permutation` encoding. It can be `swap`, `insertion` or `inversion` and it defaults to `inversion`.
- **real_mutation**: How the genes are mutated with the `real` encoding. It can be `uniform`, to get any value between the bounds, or `polynomial`, to get a value close to the current one. It defaults to `uniform`.
- **polynomial_eta**: How close the new value is with the `polynomial` mutation. It has to be a float value of 0 or more and defaults to 20. The higher it is, the closer it is.

An example of the `.yml` file can be seen following:

.. code-block:: yaml

    [mutation]
    generation_adaptative = 10

Local search section
====================

The section for the local search is only used if a function is given in the argument `local_search` when creating the population. See :doc:`usage` for more information. It has the following parameters:

- **local_search_size**: The number of individuals improved each time. It has to be an integer value and it defaults to 1.
- **local_search_interval**: The number of generations between one use of the local search and the next one. It has to be an integer value and it defaults to 1, which means that it is used in every generation.

An example of the `.yml` file can be seen following:

.. code-block:: yaml

    [local_search]
    local_search_size = 5
    local_search_interval = 10
