Genetic
--------

Here we have the code documentation for the main classes of the genetic algorithm: individual, population, configuration and problem.

.. autoclass:: mango_genetic.individual.Individual
    :members:
    :undoc-members:
    :private-members:
    :special-members: __hash__, __eq__


.. autoclass:: mango_genetic.population.Population
    :members:
    :undoc-members:
    :private-members:


.. autoclass:: mango_genetic.population.Islands
    :members:


.. autoclass:: mango_genetic.config.GeneticConfig
    :members: from_toml, is_multiobjective, number_of_children

.. autoclass:: mango_genetic.problem.Problem
    :members:
    :undoc-members:
    :private-members:
    :show-inheritance:


.. autoclass:: mango_genetic.problem.Evaluation

There is also some other helper classes that are used by the genetic algorithm that are documented below.

.. autoclass:: mango_genetic.shared.exceptions.GeneticDiversity

Encodings
=========

.. automodule:: mango_genetic.config.encodings
    :members: Real, Integer, Binary, Permutation, Categorical, Mixed

Operators
=========

.. automodule:: mango_genetic.config.operators
    :members: RandomSelection, Elitism, Rank, Order, Roulette, Tournament, OneSplit, TwoSplit, Mask, Linear, Flat, Blend, Gaussian, SBX, OX, PMX, UOBX, EdgeRecombination, AutoCrossover, CustomCrossover, Uniform, Polynomial, Flip, Swap, Insertion, Inversion, AutoMutation, CustomMutation, LocalSearch, Backup
