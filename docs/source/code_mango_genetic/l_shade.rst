Differential evolution
----------------------

For problems where all the genes are real numbers there is an alternative to the genetic algorithm: L-SHADE, a differential evolution proposed by :cite:`tanabe2014improving`. There are no operators to choose:

.. code-block:: python

    from mango_genetic.config import GeneticConfig, Real
    from mango_genetic.population import Population

    config = GeneticConfig(
        objective="min",
        encoding=Real(length=20, lower=-5, upper=5),
        algorithm="l-shade",
        max_evaluations=30_000,
        max_generations=10_000,
        seed=1,
    )
    population = Population(config, evaluator)
    population.run()

In each generation every individual :math:`x_i` has one child. It moves towards one of the best individuals, :math:`x_{best}`, and adds the difference between two others, :math:`x_a` and :math:`x_b`, which can also be an individual replaced before:

.. math::

    v_i = x_i + F_i (x_{best} - x_i) + F_i (x_a - x_b)

Each gene of the child comes from :math:`v_i` with a probability :math:`CR_i`, and from :math:`x_i` otherwise. The child replaces its parent if it is not worse.

As the changes are the differences between individuals, they adapt to the scale of each gene and to the relations between them. Besides:

- :math:`F_i` and :math:`CR_i` are random numbers around the values that gave better children in the last generations.
- The size of the population decreases linearly during the run, to explore at the beginning and to refine the best solutions at the end.

When to use it
==============

There is not a best algorithm for all the problems. These are the medians of 20 runs with 20 genes and 30000 evaluations, where 0 is the optimum. The genetic algorithm is the best one of three crossovers, ``sbx``, ``gaussian`` and ``blend``, with the mutation ``polynomial``:

.. list-table::
    :header-rows: 1

    * - Function
      - Genetic algorithm
      - L-SHADE
    * - Sphere
      - 6.5e-6
      - 5.3e-13
    * - Rotated ellipsoid, very different scales
      - 125
      - 1.2e-3
    * - Rosenbrock, genes that depend on others
      - 17.8
      - 11.1
    * - Ackley, small local optima
      - 1.5e-3
      - 7.3e-7
    * - Rastrigin, many deep local optima
      - 0.015
      - 6.2
    * - Rotated Rastrigin
      - 7.2
      - 33.2

It is a good choice to fit parameters or when a small change of the solution has a small effect on the fitness, even if the genes depend on each other. If there are many local optima the genetic algorithm is better. If you do not know how the problem is, try both.

Limits of the run
=================

The size of the population depends on how much of the run is done, so the limits are important. It uses the one that is closer of ``max_generations``, ``max_evaluations`` and ``time_limit``. Set them to what you really want to use, because if the algorithm stops much earlier, for example with ``max_stagnation``, it does not have time to refine the solution. With ``time_limit`` the result depends on the speed of the computer, even with a seed.

With ``continue_running`` the population does not grow again, so it is better to use a higher limit from the beginning.

Parameters
==========

``population_size`` is the initial size, and it is 18 for each gene by default. If the evaluation is slow and only a few thousands of solutions can be evaluated, use a smaller one. The others are in the object ``LSHADE``, although it is not usually necessary to change them:

- **final_population_size**: Number of individuals at the end, 4 by default.
- **best_share**: Share of the population from which :math:`x_{best}` is chosen, 0.11 by default. With a lower value it converges sooner.
- **memory_size**: Number of generations whose best values of :math:`F` and :math:`CR` are remembered, 6 by default.
- **archive_rate**: Number of replaced individuals that are remembered, relative to the size of the population, 2.6 by default.

The operators (**crossover**, **mutation**, **selection**, **replacement**, **offspring_size** and **avoid_duplicates**) can not be used. The constraints, the objectives with priorities, the initial solutions, the local search, the repair function, several processes and the backups work in the same way. It can not be used with ``Islands`` nor to get a Pareto front. The history has the ``population_size`` of each generation.
