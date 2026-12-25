All notable changes to the mango_genetic project will be documented in this file.

The format is based on `Keep a Changelog <https://keepachangelog.com/en/1.0.0/>`_,
and this project adheres to `Semantic Versioning <https://semver.org/spec/v2.0.0.html>`_.

[Unreleased]
------------

Added
-----
- ``GeneticConfig``, to define the configuration from Python or from a TOML file. Each operator is an object with its own parameters
- ``crossover``, ``mutation`` and ``repair`` can be functions defined by the user
- ``local_search`` parameter to improve the best individuals of each generation, controlled with the ``size`` and ``interval`` of ``LocalSearch``
- The bounds can have a different value for each gene
- ``Problem.calculate_violation`` to define constraints without adding penalties to the fitness. The individuals have the attributes ``violation`` and ``is_feasible``
- ``Problem.calculate_violation`` can return a dictionary with the name of each constraint. The individuals have the attribute ``violations``, and the history the proportion of individuals that violate each one
- ``constraints="adaptive-penalty"``, to use the solutions that violate the constraints a little during the search
- ``algorithm="l-shade"``, a differential evolution for real genes that adapts its parameters and does not need any operator
- Replacement ``diversity``, which keeps the individuals that are good or different from the others
- ``several_objectives="priority"``, for objectives where the first one is always more important than the next ones
- Several objectives with NSGA-II: ``objective`` can have one value for each objective, and the solutions are in ``Population.pareto_front``
- With several objectives, the history has the ``hypervolume`` of the front, measured from ``reference_point``, and ``max_stagnation`` stops when it does not improve
- ``sbx`` crossover and ``polynomial`` mutation for the ``real`` encoding, with the classes ``SBX`` and ``Polynomial``
- ``Population.history`` with the state of the population after each generation, and log messages controlled with the parameter ``log_interval``
- ``backup`` parameter, ``Population.save`` and ``Population.load`` to save the state of the algorithm and resume it later
- ``sigma_xi`` and ``sigma_eta`` parameters of the ``gaussian`` crossover
- ``Islands``, to evolve several populations in parallel that exchange their best individuals. Each one can have different operators, and they can be saved and resumed
- ``categorical`` encoding, for options without any order, and ``mixed`` encoding, for genes of different types
- ``permutation`` encoding, with the crossovers ``ox`` and ``pmx`` and the mutations ``swap``, ``insertion`` and ``inversion``
- ``uobx`` and ``edge-recombination`` crossovers for permutations, and ``auto`` crossover and mutation, which use more often the operators that work better in each problem
- ``avoid_duplicates`` parameter to discard the offspring with the same genes as another individual. It is true by default, except with the ``only-offspring`` replacement
- ``cache_size`` parameter. The fitness of the last solutions is remembered, to not evaluate the same one twice
- ``seed`` parameter to reproduce the results without using the global random generators
- ``time_limit`` and ``max_stagnation`` stop conditions
- ``max_evaluations`` and ``target_fitness`` stop conditions
- ``on_generation`` parameter, a function called after each generation, and the method ``cancel`` to stop the algorithm
- The evaluator can return an ``Evaluation`` with more information about the solution, which is in the attribute ``data`` of the individual
- ``stop_reason`` attribute with the condition that stopped the algorithm
- ``on_error`` parameter, to continue without the solutions that can not be evaluated, and ``evaluation_timeout``, the maximum time of each evaluation. The history has the number of ``failures``
- ``workers`` parameter to calculate the fitness in several processes. The slow solutions are sent one by one, and the fast ones in groups
- ``Problem.calculate_fitness_batch`` to calculate the fitness of all the individuals in one call
- ``initial_solutions`` argument in ``Population`` to start from known solutions

Fixed
-----
- A fitness that is not a number (NaN) made ``best`` wrong without any warning. Now it is an error, unless the solution is infeasible
- ``roulette`` selection and ``elitist-stochastic`` replacement failed with an infinite fitness
- The algorithm stopped because of the lack of diversity when the individuals had the same fitness, even if their genes were different. Now the genes are compared
- ``elitist`` replacement kept the wrong individuals when maximizing
- ``rank`` selection favoured the worst individuals; ``order`` and ``elitism`` selection used wrong positions when the population was not sorted
- ``tournament`` selection could never choose an individual with a fitness of exactly 0
- ``best`` could miss the best evaluated solution with ``random`` and ``elitist-stochastic`` replacement
- Missing optional parameters now use their documented default value instead of ``None``
- ``roulette`` selection and ``elitist-stochastic`` replacement no longer fail when all individuals have the same fitness, and the worst individual no longer gets a probability of zero when maximizing
- ``gaussian`` crossover: the spread of the children is now proportional to the distance between parents
- ``one-split`` and ``two-split`` crossover can now cut before the last gene, and work with 2 and 3 genes respectively
- ``only-offspring`` replacement keeps the population size constant with an odd population size or ``linear`` crossover
- ``integer`` encoding failed on Python 3.12 when mutating
- A mutation rate of 1 caused an infinite loop
- ``adaptative`` mutation control failed with a mean fitness of 0 and was inverted with a negative mean

Changed
-------
- With the default configuration the individuals are always different, so the algorithm rarely stops because of the lack of diversity. The results are better with discrete genes, but it can run for more generations: use ``max_stagnation`` or ``time_limit`` to stop before
- **Breaking**: ``GeneticConfig`` replaces ``GeneticBaseConfig``, and some parameters have a new name. The documentation of the configuration has a table with the old and new ones
- ``run`` and ``continue_running`` no longer raise ``GeneticDiversity`` when the population converges: they finish and set ``stop_reason`` to ``diversity``
- Parameters with an invalid value, or that can not be used together, raise a ``ValueError`` when the configuration is created
- Selection and crossover are faster, between 3 and 7 times in runs with a cheap fitness function
- An individual only keeps its parents until it becomes a parent itself, to not keep all its ancestors in memory. ``parents_idx`` is always available
- A lower bound greater than the upper one now raises a ``ValueError``
- The size of the tournament has to be between 1 and ``population_size``
- ``offspring_size`` is now respected (it was ignored). If it is not set it is still equal to ``population_size``. With ``only-offspring`` replacement it can not be smaller than ``population_size``
- The ``gaussian`` crossover uses a ``sigma_eta`` of 0.5 instead of 0.35, to not lose diversity in each generation. The results are better, mainly with many genes
- An individual receives at most as many mutations as genes per generation
- Results obtained with a fixed random seed can differ from previous versions

Removed
-------
- **Breaking**: ``GeneticBaseConfig``, the ``.cfg`` files and ``ConfigurationError``
- The ``morphology`` crossover, which was never implemented

[1.0.3] - 2026-10-27
--------------------

Changed
-------
- Allow ``numpy>=1.24.4,<3.0.0`` (was ``<2.0.0``)
- Depend on ``mango>=1.0.3,<2.0.0`` instead of the exact pin ``mango==1.0.2``

Removed
-------
- Dropped Python 3.10 support (end of life since 2026-10); ``requires-python`` is now ``>=3.11``

Security
--------
- Require ``mango>=1.0.3``, ``certifi>=2026.10.19,<2027.0.0`` and ``urllib3>=2.8.0``
- Refreshed ``uv.lock`` to patched versions of vulnerable dependencies

[1.0.1] - 2025-09-29
--------------------

Added
-----
- Updated mango dependency version
- Core genetic algorithm framework
- Individual and population management classes
- Selection, crossover, mutation, and replacement algorithms
- Configuration system for genetic algorithm parameters
- Base classes for extensible genetic algorithm implementation
- Standalone package structure for genetic algorithms module
- Integration with uv package manager
- Enhanced dependency management with numpy and mango core
- Comprehensive testing infrastructure with pytest

Changed
-------
- Migrated from integrated module to standalone package
- Updated project configuration and dependencies
- Enhanced documentation structure with theory and code separation

Features
--------
- Individual management with customizable fitness functions
- Population control and evolution mechanisms
- Multiple selection strategies
- Various crossover and mutation operators
- Configurable stopping criteria
- Modular architecture for easy extension
