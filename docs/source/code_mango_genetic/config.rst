Configuration
--------------

The configuration of the genetic algorithm (GA) is an object of the class :class:`GeneticConfig<mango_genetic.config.GeneticConfig>`. It is a `Pydantic <https://docs.pydantic.dev>`_ model, so the values are checked when it is created and the errors say which one is wrong.

It can be created from Python:

.. code-block:: python

    from mango_genetic.config import SBX, GeneticConfig, Polynomial, Real, Tournament

    config = GeneticConfig(
        objective="min",
        encoding=Real(length=10, lower=-5, upper=5),
        selection=Tournament(size=3),
        crossover=SBX(eta=15),
        mutation=Polynomial(rate=0.3, eta=20),
        population_size=100,
        max_generations=200,
        seed=42,
    )

Each operator is an object with its own parameters. If the default ones are enough, use its name:

.. code-block:: python

    config = GeneticConfig(
        objective="min",
        encoding=Real(length=10, lower=-5, upper=5),
        crossover="sbx",
    )

The configuration can not be changed after creating it.

TOML files
==========

The configuration can also be in a `TOML <https://toml.io>`_ file, with the same names. This one is the same as the first example:

.. code-block:: toml

    objective = "min"
    population_size = 100
    max_generations = 200
    seed = 42

    [encoding]
    type = "real"
    length = 10
    lower = -5
    upper = 5

    [selection]
    type = "tournament"
    size = 3

    [crossover]
    type = "sbx"
    eta = 15

    [mutation]
    type = "polynomial"
    rate = 0.3
    eta = 20

The operators without parameters can also be written with their name, such as ``crossover = "sbx"``. In TOML these lines have to be before the first section.

Other parameters can be added or replaced when reading the file. The functions, which can not be in the file, are given in this way:

.. code-block:: python

    config = GeneticConfig.from_toml("config.toml", seed=1, repair=repair)

General parameters
==================

Only **objective**, **encoding** and **crossover** are required, and **crossover** is not used with ``algorithm="l-shade"``.

- **objective**: ``min`` or ``max``. If there are several objectives, a list with the direction of each of them, such as ``["min", "max"]``. See :doc:`usage` for more information.
- **several_objectives**: How the solutions are compared if there are several objectives: ``pareto``, which is the default, or ``priority``. See :doc:`usage`.
- **encoding**: The type, number and bounds of the genes. See below.
- **algorithm**: ``genetic``, which is the default, or ``l-shade`` (or an ``LSHADE`` object with its parameters) for a differential evolution that does not use the operators. See :doc:`l_shade`.
- **crossover**: How the children are created. See below.
- **mutation**: How the children are changed. By default it is ``uniform``, ``flip`` or ``inversion``, depending on the encoding.
- **selection**: How the parents are selected. It defaults to ``tournament``.
- **replacement**: Which individuals survive. It can be ``elitist``, ``diversity`` (or a ``Diversity`` object with the parameters **distance**, **elite** and **neighbours**), ``elitist-stochastic``, ``random`` or ``only-offspring`` and it defaults to ``elitist``. See :doc:`replacement`.
- **population_size**: The number of individuals. It defaults to 100, or to 18 for each gene with ``l-shade``.
- **offspring_size**: The number of children of each generation. It defaults to **population_size**.
- **constraints**: How the solutions that violate the constraints are compared: ``feasible-first``, which is the default, or ``adaptive-penalty`` (or an ``AdaptivePenalty`` object with the parameter **feasible_share**). See :doc:`usage`.
- **avoid_duplicates**: If it is true, the children with the same genes as another individual are discarded before the replacement. It defaults to true, except with the replacement ``only-offspring``, which does not allow it. See :doc:`replacement`.
- **cache_size**: The number of solutions whose fitness is remembered, to not evaluate them again. It defaults to 10000. If the fitness is random, use 0. See :doc:`usage`.
- **repair**: A function that makes a solution valid. See :doc:`usage`.
- **local_search**: A function that improves a solution, or a ``LocalSearch`` object with the parameters **function**, **size** (individuals improved each time, 1 by default) and **interval** (generations between one use and the next one, 1 by default). See :doc:`usage`.
- **max_generations**: The maximum number of generations. It defaults to 500.
- **time_limit**: The maximum time in seconds of each run. By default there is no limit.
- **max_stagnation**: The number of generations in a row without improving the best solution after which the GA stops. With several objectives, without improving the hypervolume. By default this condition is not used.
- **max_evaluations**: The maximum number of solutions evaluated since the beginning. By default there is no limit.
- **target_fitness**: The fitness that is good enough to stop. By default this condition is not used.
- **reference_point**: With several objectives, the value of each of them from which the hypervolume is measured. By default it is calculated from the first population. See :doc:`usage`.
- **on_generation**: A function that is called after each generation. See :doc:`usage`.
- **seed**: The seed for the random numbers. With a seed the results can be reproduced, and they do not depend on other code that uses random numbers. By default the global generators of `random` and `numpy.random` are used.
- **workers**: The number of processes used to calculate the fitness. It defaults to 1, which means that everything runs in the current process. See :doc:`usage`.
- **on_error**: What to do when a solution can not be evaluated: ``raise``, which is the default, stops with the error, and ``discard`` continues with the other solutions. See :doc:`usage`.
- **evaluation_timeout**: The maximum time of the evaluation of a solution, in seconds. By default there is no limit. See :doc:`usage`.
- **log_interval**: The number of generations between two log messages with the state of the population. By default only the start and the end are logged. See :doc:`usage`.
- **backup**: The path of the file where the state is saved, or a ``Backup`` object with the parameters **path** and **interval** (generations between one backup and the next one, 10 by default). By default there is no backup. See :doc:`usage`.

Encoding
========

.. list-table::
    :header-rows: 1

    * - Class
      - Name
      - Parameters
    * - ``Real``
      - ``real``
      - **length**, **lower** and **upper**
    * - ``Integer``
      - ``integer``
      - **length**, **lower** and **upper**
    * - ``Binary``
      - ``binary``
      - **length**. Optionally, **lower** and **upper**, to fix some genes
    * - ``Permutation``
      - ``permutation``
      - **length**. The genes are always the values from 0 to **length** - 1
    * - ``Categorical``
      - ``categorical``
      - **length** and **options**. Each gene is the position of one of the options, which do not have any order
    * - ``Mixed``
      - ``mixed``
      - **parts**: the name and the encoding of each part, to have genes of different types. See :doc:`usage`

The bounds are one number for all the genes, or a sequence with one value for each of them. To fix a gene, use the same lower and upper bound:

.. code-block:: python

    encoding = Integer(length=3, lower=0, upper=[5, 20, 100])

Selection
=========

.. list-table::
    :header-rows: 1

    * - Class
      - Name
      - Parameters
    * - ``Tournament``
      - ``tournament``
      - **size**: individuals of each tournament, 2 by default
    * - ``Elitism``
      - ``elitism``
      - **size**: individuals that can be selected, 20 by default
    * - ``Rank``
      - ``rank``
      - **pressure**: from 1 to 2, 2 by default
    * - ``Order``
      - ``order``
      -
    * - ``Roulette``
      - ``roulette``
      -
    * - ``RandomSelection``
      - ``random``
      -

Crossover
=========

.. list-table::
    :header-rows: 1

    * - Class
      - Name
      - Encodings
      - Parameters
    * - ``Mask``
      - ``mask``
      - All but permutation
      -
    * - ``OneSplit``
      - ``one-split``
      - All but permutation
      -
    * - ``TwoSplit``
      - ``two-split``
      - All but permutation
      -
    * - ``Blend``
      - ``blend``
      - Real and mixed
      - **expansion**: 0.1 by default
    * - ``SBX``
      - ``sbx``
      - Real and mixed
      - **eta**: how similar the children are to their parents, 15 by default
    * - ``Linear``
      - ``linear``
      - Real and mixed
      -
    * - ``Flat``
      - ``flat``
      - Real and mixed
      -
    * - ``Gaussian``
      - ``gaussian``
      - Real
      - **sigma_xi**: spread along the line of the parents, 0.25 by default. **sigma_eta**: spread in the other directions, 0.5 by default
    * - ``OX``
      - ``ox``
      - Permutation
      -
    * - ``PMX``
      - ``pmx``
      - Permutation
      -
    * - ``UOBX``
      - ``uobx``
      - Permutation
      -
    * - ``EdgeRecombination``
      - ``edge-recombination``
      - Permutation
      -
    * - ``AutoCrossover``
      - ``auto``
      - Permutation
      - **operators**: names of the crossovers that can be used, by default the other four for permutations

A function can also be used. See :doc:`usage`. To choose the operators for a permutation, see :ref:`permutation-operators-label`.

Mutation
========

.. list-table::
    :header-rows: 1

    * - Class
      - Name
      - Encodings
      - Parameters
    * - ``Uniform``
      - ``uniform``
      - Real, integer, categorical and mixed
      -
    * - ``Polynomial``
      - ``polynomial``
      - Real and mixed
      - **eta**: how close the new value is to the current one, 20 by default
    * - ``Flip``
      - ``flip``
      - Binary
      -
    * - ``Swap``
      - ``swap``
      - Permutation
      -
    * - ``Insertion``
      - ``insertion``
      - Permutation
      -
    * - ``Inversion``
      - ``inversion``
      - Permutation
      -
    * - ``AutoMutation``
      - ``auto``
      - Permutation
      - **operators**: names of the mutations that can be used, by default the other three for permutations

All of them have two more parameters:

- **rate**: The mutation rate. It is a number between 0 and 1, or ``gene-based`` or ``population-based`` to calculate it. It defaults to 0.1.
- **adapt_every**: The number of generations between two adjustments of the rate, depending on the diversity of the population. By default the rate does not change.

A function can also be used, or a ``CustomMutation`` object to choose its rate. See :doc:`mutation` and :doc:`usage`.

.. _migration-label:

Changes from version 1
======================

``GeneticBaseConfig`` and the ``.cfg`` files are not available since version 2. The parameters have these new names:

.. list-table::
    :header-rows: 1

    * - Version 1
      - Version 2
    * - ``optimization_objective``
      - ``objective``
    * - ``encoding``, ``gene_length``, ``gene_min_value``, ``gene_max_value``
      - ``encoding=Real(length=..., lower=..., upper=...)``
    * - ``mutation_base_rate``
      - ``mutation=Uniform(rate=...)``
    * - ``mutation_control = gene-based`` or ``population-based``
      - ``mutation=Uniform(rate="gene-based")`` or ``mutation=Uniform(rate="population-based")``
    * - ``mutation_control = adaptative``, ``generation_adaptative``
      - ``mutation=Uniform(adapt_every=...)``
    * - ``elitism_size``
      - ``selection=Elitism(size=...)``
    * - ``tournament_size``
      - ``selection=Tournament(size=...)``
    * - ``rank_pressure``
      - ``selection=Rank(pressure=...)``
    * - ``blend_expansion``
      - ``crossover=Blend(expansion=...)``

With the ``binary`` encoding, use ``Flip`` instead of ``Uniform``. The other parameters keep their name.
