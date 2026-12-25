Mango Genetic
=============

A Python library for implementing genetic algorithms and evolutionary computation methods.

Overview
--------

Mango Genetic provides a comprehensive framework for building and running genetic algorithms. It includes implementations of various genetic operators such as selection, crossover, mutation, and replacement strategies.

Features
--------

**Individual Management**
- Base classes for representing individuals with different encoding types (real, binary, integer, permutation, categorical, or several of them mixed)

**Population Control**
- Population management with configurable size and generation limits

**Selection Methods**
- Multiple selection strategies including roulette wheel, tournament, rank-based, and elitism

**Crossover Operators**
- Various crossover methods like blend, one-split, two-split, linear, flat, gaussian, SBX, mask, and OX, PMX, UOBX and edge recombination for permutations
- Automatic choice of the crossover and the mutation of permutations

**Mutation Control**
- Configurable mutation rates with static, adaptive, gene-based, and population-based approaches

**Differential Evolution**
- L-SHADE as an alternative to the genetic algorithm for real numbers, without operators to choose

**Custom Operators**
- Crossover, mutation, repair and local search functions defined by the user

**Several Objectives**
- Pareto front of problems with two or more objectives, with NSGA-II, and its hypervolume to measure the progress, or objectives by priority

**Islands**
- Several populations that evolve in parallel and exchange individuals, with the same or different operators

**Constraints**
- Constraints separated from the fitness, without penalties to adjust, with their own names, and an optional penalty that adapts itself

**Run Control**
- Limits of time, generations, evaluations and stagnation, a target fitness, and a function called after each generation to show the progress or cancel

**History and Logging**
- Fitness, diversity and time of each generation

**Save and Resume**
- Backups of long runs, which can be resumed with the same result

**Replacement Strategies**
- Different replacement methods including elitist, elitist with diversity (as in the hybrid genetic search of Vidal), stochastic elitist, random, and offspring-only

**Configuration System**
- Configuration from Python or from a TOML file, with an object for each operator and validated with Pydantic

Installation
------------

**Using uv:**

.. code-block:: bash

   uv add mango-genetic

**Using pip:**

.. code-block:: bash

   pip install mango-genetic

Dependencies
------------

- Python >= 3.11
- numpy >= 1.24.4
- mango >= 1.0.3
- pydantic >= 2.4.2

Quick Start
-----------

.. code-block:: python

   from mango_genetic.config import SBX, GeneticConfig, Polynomial, Real
   from mango_genetic.population import Population

   def fitness_function(genes):
       return (genes**2).sum()

   config = GeneticConfig(
       objective="min",
       encoding=Real(length=10, lower=-5, upper=5),
       crossover=SBX(eta=15),
       mutation=Polynomial(rate=0.3),
       max_generations=200,
   )

   # Create population and run genetic algorithm
   population = Population(config, fitness_function)
   population.run()
   print(population.best.fitness, population.best.genes)

Documentation
-------------

For detailed documentation, visit the `Mango Documentation <https://baobabsoluciones.github.io/mango/>`_.

License
-------

This project is licensed under the Apache Software License.


Support
-------

For questions, issues, or contributions, please contact:

- Email: mango@baobabsoluciones.es
- Create an issue on the repository

---

Made with ❤️ by `baobab soluciones <https://baobabsoluciones.es/>`_