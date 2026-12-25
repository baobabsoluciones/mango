Usage
--------

In this section of the documentation an small example of how to use the genetic algorithm (GA) module is given.

For the example we are going to use as the optimization objective the Ackley function (:meth:`ackley<mango.benchmark.optimization.ackley.ackley>`).

First we need to import the GA module and the Ackley function:

.. code-block:: python

    from mango.benchmark.optimization.ackley import ackley
    from mango_genetic.population import Population
    from mango_genetic.config import Blend, GeneticConfig, Real, Uniform

Then we have to define the configuration that we are going to use:

.. code-block:: python

    config = GeneticConfig(
        objective="min",
        encoding=Real(length=100, lower=-32.768, upper=32.768),
        selection="roulette",
        crossover=Blend(expansion=0.5),
        mutation=Uniform(rate=0.2),
        replacement="elitist",
        population_size=50,
        max_generations=300,
    )

It can also be read from a TOML file. All the parameters are explained in :doc:`config`.

Now we can create the population:

.. code-block:: python

    population = Population(config, ackley)

And we run the GA:

.. code-block:: python

    population.run()

If good solutions are already known, for example from a constructive heuristic, they can be included in the first population. The rest of the individuals are generated randomly:

.. code-block:: python

    population = Population(config, ackley, initial_solutions=[known_solution])

Once the model has finished we can get the best individual, its fitness and solution:

.. code-block:: python

    best_individual = population.best
    best_fitness = best_individual.fitness
    best_solution = best_individual.genes

As it can be seen running a genetic algorithm to optimize a function is very easy and requires a few lines of code. In order to use any other function we can just have a method that receives the genes (as the :meth:`ackley<mango.benchmark.optimization.ackley.ackley>` function does) or we can use the :class:`Problem<mango_genetic.problem.Problem>`, creating a subclass and defining the :meth:`calculate_fitness<mango_genetic.problem.Problem.calculate_fitness>` method.

This would be done as follows:

.. code-block:: python

    from mango_genetic.problem import Problem

    class MyProblem(Problem):
        def calculate_fitness(self, genes):
            # Calculate the fitness of the individual
            # ...
            return fitness
    problem = MyProblem()
    population = Population(config, problem)
    population.run()

History and logging
===================

After running, :attr:`history` has a dictionary for each generation, with the fitness, the diversity, the evaluations and the time. It can be converted to a table to see how the algorithm converged:

.. code-block:: python

    import pandas as pd

    history = pd.DataFrame(population.history)
    history.plot(x="generation", y=["best_fitness", "mean_fitness"])

It is useful to adjust the parameters. If the diversity falls very soon, the population has converged too early: try a higher mutation rate or a bigger population. If the best fitness has not improved for a long time, use ``max_stagnation`` to stop before.

The meaning of each value is in the documentation of :class:`Population<mango_genetic.population.Population>`.

To follow a run while it is working, show the messages of the logger ``mango_genetic`` and set the parameter ``log_interval`` to the number of generations between messages:

.. code-block:: python

    from mango.logging import get_configured_logger

    get_configured_logger("mango_genetic")
    population.run()

.. code-block:: text

    Generation 50: best fitness 12.4, diversity 98%, 5100 evaluations, 1.3 s

Progress and cancellation
=========================

The parameter ``on_generation`` is a function that is called after each generation, and after evaluating the first population. It receives the population, so it can be used to show the progress in an application. To stop the algorithm, call :meth:`cancel<mango_genetic.population.Population.cancel>`:

.. code-block:: python

    def update(population):
        record = population.history[-1]
        progress.show(record["generation"], record["best_fitness"])
        if progress.is_cancelled:
            population.cancel()

    config = GeneticConfig(
        objective="min",
        encoding=Real(length=100, lower=-32.768, upper=32.768),
        crossover="blend",
        on_generation=update,
    )

The function runs in the main process, so if it is slow the algorithm is slower. The method ``cancel`` can also be called from another thread. In both cases ``stop_reason`` is ``cancelled``, and the best solution found is available as usual.

More information about each solution
====================================

Sometimes calculating the fitness gives other useful values, such as the parts of a cost. To keep them, return an ``Evaluation`` instead of only the fitness. The values are in the attribute ``data`` of each individual:

.. code-block:: python

    from mango_genetic.problem import Evaluation

    def evaluate(genes):
        costs = simulate(genes)
        return Evaluation(costs.mean(), data={"median": np.median(costs)})

    population = Population(config, evaluate)
    population.run()
    print(population.best.fitness, population.best.data["median"])

There are some things to take into account when using it:

- The data can be any object and the algorithm does not use it.
- In :meth:`calculate_fitness_batch<mango_genetic.problem.Problem.calculate_fitness_batch>`, return one ``Evaluation`` with the fitness of all the solutions and a list with the data of each of them.
- The data of the last solutions evaluated is kept in memory, up to ``cache_size``. If it is big, use a smaller ``cache_size``.
- To use ``backup``, the data can only have numbers, text, lists, arrays and dictionaries with text keys. When it is loaded, the tuples and the arrays are lists.

Save and resume
===============

In long runs, the state can be saved to a file from time to time, so that the work is not lost if the process stops. Set the parameter ``backup`` of the configuration to the path of the file, or to a ``Backup`` object to choose also how often it is written:

.. code-block:: python

    from pathlib import Path

    from mango_genetic.config import Backup

    path = Path("backup.npz")
    config = GeneticConfig(
        objective="min",
        encoding=Real(length=100, lower=-32.768, upper=32.768),
        crossover="blend",
        seed=42,
        backup=Backup(path=path, interval=20),
    )

    if path.exists():
        population = Population.load(path, config, ackley)
    else:
        population = Population(config, ackley)
    population.run()

With this code, running the script again continues from the last backup. The check is important: a new population with the same path replaces the file.

The state can also be saved at any other moment between runs with :meth:`save<mango_genetic.population.Population.save>`.

There are some things to take into account when resuming a run:

- With the same configuration and a ``seed``, the result is the same as without the interruption. Without a ``seed`` it is a valid result, but a different one.
- The objective, the encoding and ``population_size`` have to be the same. The other parameters can change, for example to use a higher ``max_generations`` or another crossover.
- The configuration and the evaluator are not in the file, so they have to be given again. If the evaluator or the functions of the user keep their own state, it is lost.
- The time limit starts again in each run. The evaluations and the time of the history are accumulated.

Several objectives
==================

When there are several objectives in conflict, such as cost and quality, there is not a single best solution. The result is the Pareto front: the solutions that can not improve one objective without making another one worse. It is calculated with NSGA-II :cite:p:`deb2002fast`.

To use it, set the direction of each objective in the configuration, with a ``tournament`` selection and an ``elitist`` replacement:

.. code-block:: python

    config = GeneticConfig(
        objective=["min", "max"],
        encoding=Real(length=30, lower=0, upper=1),
        selection="tournament",
        crossover="sbx",
        mutation="polynomial",
        replacement="elitist",
    )

The fitness function has to return one value for each objective, in the same order:

.. code-block:: python

    def cost_and_quality(genes):
        return genes @ costs, genes @ qualities

    population = Population(config, cost_and_quality)
    population.run()

    for individual in population.pareto_front:
        print(individual.genes, individual.fitness)

There are some things to take into account when using several objectives:

- The front has at most ``population_size`` solutions, so use a bigger population to have more alternatives.
- With the ``real`` encoding, the original algorithm uses the ``sbx`` crossover and the ``polynomial`` mutation.
- It works better with two or three objectives. With more, almost no solution dominates another and the search loses direction.
- The attribute ``best`` is ``None``, and the parameters ``target_fitness`` and ``adapt_every`` and the ``roulette`` selection can not be used.
- Constraints work in the same way: a feasible solution dominates any infeasible one. A ``local_search`` only replaces a solution if the new one dominates it.
- :meth:`calculate_fitness_batch<mango_genetic.problem.Problem.calculate_fitness_batch>` has to return a matrix with one solution in each row and one objective in each column.

To know if the solutions are still improving, :attr:`history` has the hypervolume :cite:p:`zitzler1999multiobjective` of each generation. It is the area, or the volume, between the front and a reference point that is worse than all of its solutions, so it is higher when the front is closer to the best values, and also when it is wider:

.. code-block:: python

    import matplotlib.pyplot as plt

    plt.plot([record["hypervolume"] for record in population.history])

With ``max_stagnation``, the algorithm stops when the hypervolume does not improve at least 0.01 % during that number of generations. As the front improves in small steps, use at least 50 generations.

The reference point is calculated from the first population, a bit worse than its worst values, and it does not change afterwards. It is in :attr:`reference_point`. The hypervolumes of two runs can only be compared if they have the same one, so set the parameter ``reference_point`` in that case, for example with the highest cost and the lowest quality that are acceptable:

.. code-block:: python

    config = GeneticConfig(
        objective=["min", "max"],
        reference_point=[1000, 0],
        max_stagnation=50,
        ...
    )

The solutions that are worse than the reference point in any objective do not add anything to the hypervolume, although they can be in the front. With two or three objectives it is fast to calculate. With more, it is only calculated if ``max_stagnation`` or ``reference_point`` are set: with 100 solutions it takes around 0.03 seconds in each generation with four objectives, 0.15 with five and more than 1 with six.

Objectives with priorities
--------------------------

If one objective is always more important than the others, there is no need to choose between the solutions of a front. With ``several_objectives="priority"`` the first objective decides, and each of the next ones is only used when the previous ones are equal. For example, to use as few vehicles as possible and, with the same number of vehicles, to drive less kilometres:

.. code-block:: python

    config = GeneticConfig(
        objective=["min", "min"],
        several_objectives="priority",
        encoding=Permutation(length=100),
        crossover="ox",
    )

    def vehicles_and_distance(genes):
        routes = split_routes(genes)
        return len(routes), sum(route_length(route) for route in routes)

    population = Population(config, vehicles_and_distance)
    population.run()
    print(population.best.fitness)

It gives the same order as adding the objectives with a very big weight, without having to choose it and without losing precision. There is a single best solution, in :attr:`best`, and all the selections, replacements and stop conditions can be used, except ``target_fitness`` and ``adapt_every``.

The second objective only matters if there are ties in the first one. If the first one has decimals, such as a cost, round it to the difference that is important, for example ``round(cost / 100)``.

Constraints
===========

If some solutions are not valid, implement the method :meth:`calculate_violation<mango_genetic.problem.Problem.calculate_violation>`. It returns how much the solution violates the constraints, and 0 if it is feasible. The fitness does not need any penalty:

.. code-block:: python

    class Knapsack(Problem):
        def __init__(self, values, weights, capacity):
            super().__init__()
            self.values = values
            self.weights = weights
            self.capacity = capacity

        def calculate_fitness(self, genes):
            return genes @ self.values

        def calculate_violation(self, genes):
            return max(0, genes @ self.weights - self.capacity)

    population = Population(config, Knapsack(values, weights, capacity))
    population.run()

    if population.best.is_feasible:
        print(population.best.fitness)
    else:
        print("No feasible solution was found", population.best.violation)

The solutions are compared with the rules proposed by Deb in 2000:

- A feasible solution is better than an infeasible one.
- Between two feasible solutions, the one with better fitness is better.
- Between two infeasible solutions, the one with the lowest violation is better.

If there are several constraints, return a dictionary with their names. The violation is the sum of all of them, without the negative ones, because a constraint with some margin does not compensate another one:

.. code-block:: python

    def calculate_violation(self, genes):
        return {
            "weight": genes @ self.weights / self.max_weight - 1,
            "volume": genes @ self.volumes / self.max_volume - 1,
        }

Then :attr:`violations` has how much an individual violates each constraint, and the history the proportion of individuals that violate each of them. They help to explain why there is no feasible solution, and to find the constraint that is too tight:

.. code-block:: python

    print(population.best.violations)
    print(population.history[-1]["violated"])

There are some things to take into account when using constraints:

- If the constraints have different units, divide each of them by a reference value, such as its limit, so that one does not hide the others.
- With equality constraints between real numbers, subtract a small tolerance from the violation. If not, no solution would be feasible.
- If there is a simple way to make a solution valid, a ``repair`` function is an alternative, as all the solutions are then feasible.
- If the best solutions are at the limit of the constraints, try the adaptive penalty of the next section.
- To calculate the violation of all the solutions at once, implement :meth:`calculate_violation_batch<mango_genetic.problem.Problem.calculate_violation_batch>`.

Adaptive penalty
----------------

The rules of Deb remove the infeasible solutions very soon. If the constraints are tight, a solution that violates them a little can be the way to a better feasible one. With the adaptive penalty of :cite:`vidal2012hybrid` those solutions can survive, because all of them are compared by their fitness plus a penalty:

.. code-block:: python

    config = GeneticConfig(
        ...
        constraints="adaptive-penalty",
    )

The penalty is the violation multiplied by a weight. The first weight makes the highest violation as important as the difference between the best and the worst fitness. Then, in each generation, it increases by 10% if less than 30% of the children are feasible, and it decreases if there are more than 50%. These limits can be changed with ``AdaptivePenalty(feasible_share=(0.3, 0.5))``. The weight of each generation is in the history, in ``penalty``.

:attr:`best` is always the best feasible solution, if any was found. The population can have infeasible solutions with a better fitness until the end.

It needs that the fitness of the infeasible solutions makes sense. If it does not, for example because it is always 0, use the default rules, ``feasible-first``. It can not be used with several objectives nor with ``l-shade``.

Options and genes of different types
====================================

If a decision is one of several options without any order, use the encoding ``Categorical``. The genes are the positions of the options, and the method ``decode`` of the encoding converts them to the options:

.. code-block:: python

    encoding = Categorical(length=10, options=["car", "train", "plane"])

    def cost(genes):
        return sum(prices[transport] for transport in encoding.decode(genes))

If there are decisions of different types, use ``Mixed`` with the name and the encoding of each part. Then ``decode`` returns a dictionary with the values of each part:

.. code-block:: python

    encoding = Mixed(
        parts={
            "price": Real(length=3, lower=0, upper=10),
            "units": Integer(length=3, lower=0, upper=100),
            "shop": Categorical(length=1, options=["Madrid", "Paris"]),
            "is_open": Binary(length=5),
        }
    )

    def profit(genes):
        values = encoding.decode(genes)
        return simulate(values["price"], values["units"], values["shop"][0], values["is_open"])

    config = GeneticConfig(
        objective="max",
        encoding=encoding,
        crossover="sbx",
        mutation=Polynomial(rate=0.5),
    )
    population = Population(config, profit)
    population.run()
    print(encoding.decode(population.best.genes))

Each gene is changed depending on its type. The crossovers ``sbx``, ``blend``, ``flat`` and ``linear`` are applied to the real genes, and the others are copied from one of the parents. In the same way, the ``polynomial`` mutation is applied to the real genes, and the others get any other value.

There are some things to take into account when using these encodings:

- The method ``encode`` is the opposite of ``decode``. It is useful to create the ``initial_solutions``.
- ``decode`` also works with a matrix with one solution in each row, to use it in :meth:`calculate_fitness_batch<mango_genetic.problem.Problem.calculate_fitness_batch>`.
- The functions of the user, such as ``repair``, receive the genes and not the decoded values. In a mixed encoding they are all in one array of real numbers, although only the genes of the real parts can have decimals.
- A permutation can not be a part of a mixed encoding.

Custom operators
================

If the operators included in mango do not fit the problem, :class:`GeneticConfig<mango_genetic.config.GeneticConfig>` accepts functions to use instead:

- **crossover**: receives the genes of two parents and a random generator, and returns the genes of one or more children.
- **mutation**: receives the genes of one individual and a random generator, and returns the new genes. It is called at most once for each child, with a probability equal to the mutation rate. To change the rate, use ``CustomMutation(function=exchange, rate=0.3)``.
- **repair**: receives the genes of one individual and returns valid ones. It is applied to every solution, including the ones of the first population, before calculating its fitness.

For example, to choose exactly 3 of the 10 elements that are available:

.. code-block:: python

    def keep_three(genes):
        chosen = np.flatnonzero(genes)
        missing = np.flatnonzero(genes == 0)
        genes[chosen[3:]] = 0
        genes[missing[: max(0, 3 - len(chosen))]] = 1
        return genes

    def exchange(genes, random):
        genes[random.choice(np.flatnonzero(genes))] = 0
        genes[random.choice(np.flatnonzero(genes == 0))] = 1
        return genes

    config = GeneticConfig(
        objective="min",
        encoding=Binary(length=10),
        crossover="mask",
        mutation=exchange,
        repair=keep_three,
    )
    population = Population(config, evaluate)
    population.run()

There are some things to take into account when using these functions:

- The random generator has the methods of ``numpy.random``. If the functions use only that one, the results can be reproduced with the parameter ``seed``.
- The functions receive copies of the genes, so they can modify them, but they always have to return the result.
- The result has to be valid for the encoding: with the right number of genes, without decimals if the encoding is not ``real``, and a permutation if it is ``permutation``. If not, a ``ValueError`` is raised. The values out of the bounds are moved to the closest bound.

Local search
============

Genetic algorithms are good at finding promising areas, but slow at refining a solution. If there is a way to improve a solution with small changes, it can be given in the parameter ``local_search``. It receives the genes of one individual and returns the improved ones.

For example, in a route we can reverse parts of it while the distance gets shorter (2-opt):

.. code-block:: python

    def two_opt(genes):
        size = len(genes)
        improved = True
        while improved:
            improved = False
            for i in range(size - 1):
                for j in range(i + 2, size - (i == 0)):
                    a, b = genes[i], genes[i + 1]
                    c, d = genes[j], genes[(j + 1) % size]
                    change = distances[a, c] + distances[b, d]
                    change -= distances[a, b] + distances[c, d]
                    if change < -1e-9:
                        genes[i + 1 : j + 1] = genes[i + 1 : j + 1][::-1].copy()
                        improved = True
        return genes

    config = GeneticConfig(
        objective="min",
        encoding=Permutation(length=len(distances)),
        crossover="ox",
        local_search=LocalSearch(function=two_opt, size=5, interval=10),
    )
    population = Population(config, route_length)
    population.run()

It is applied to the best individuals of the first population and to the best children of each generation. The parameters ``size`` and ``interval`` control how many and how often. With the default ones, ``local_search=two_opt`` is enough. The new genes are only used if their fitness is better, and they are inherited by the children of the individual.

There are some things to take into account when using a local search:

- It is usually the slowest part, so start with few individuals. With the parameter ``workers`` the individuals are improved in several processes, with the same requirements as the evaluation.
- If there is a ``repair`` function, it is also applied to the result.

Faster evaluation
=================

Most of the time of a genetic algorithm is usually spent calculating the fitness. There are two ways to make it faster, which can be combined.

Besides, the fitness of the last solutions is remembered, so the same solution is not evaluated twice. It is common with discrete genes: in some tests, between 14% and 49% of the solutions were repeated. The parameter ``cache_size`` is the number of solutions, 10000 by default. As the fitness has to depend only on the genes, use ``cache_size=0`` if it is random.

**Evaluate all the solutions at once.** If the fitness can be calculated with array operations, implement :meth:`calculate_fitness_batch<mango_genetic.problem.Problem.calculate_fitness_batch>`. It receives a matrix with one solution in each row and returns one value for each of them:

.. code-block:: python

    class Sphere(Problem):
        def calculate_fitness(self, genes):
            return (genes**2).sum()

        def calculate_fitness_batch(self, genes):
            return (genes**2).sum(axis=1)

**Evaluate in several processes.** Set the parameter ``workers`` of the configuration, such as ``workers=4``. The result is the same as with one process. It pays off when calculating the fitness of one solution takes around 1 ms or more, as sending the solutions to the processes also takes time.

There are some things to take into account when using several processes:

- The function or the :class:`Problem<mango_genetic.problem.Problem>` has to be defined in a module, not inside another function, and on Windows and macOS the code that runs the genetic algorithm has to be inside ``if __name__ == "__main__":``.
- The solutions that take more than 10 milliseconds are sent to the processes one by one, so the processes are always busy even if some solutions are much slower than others. The faster ones are sent in groups, because sending them takes longer than calculating them. It is decided automatically with the time of the previous generation.
- Each process has its own copy of the problem, so changes made to it or to the genes while calculating the fitness are lost.
- The fitness has to depend only on the genes. If it uses random numbers the results can not be reproduced.

Evaluations that fail
=====================

By default, the algorithm stops with the original error if the evaluation of a solution raises an exception, if its fitness is not a number (NaN) or if its process dies. The error has a note with the genes of the solution, which are also in :attr:`last_failure`, and the best solution found until then is still in :attr:`best`.

In a long run, or when the solutions are evaluated with a simulator that fails sometimes, it can be better to continue with the other ones:

.. code-block:: python

    config = GeneticConfig(
        objective="min",
        encoding=Real(length=20, lower=-5, upper=5),
        crossover="sbx",
        workers=4,
        on_error="discard",
        evaluation_timeout=60,
    )
    population = Population(config, simulate)
    population.run()
    print(population.history[-1]["failures"], population.last_failure)

With ``on_error="discard"``, a solution that can not be evaluated is worse than any other one: it is infeasible with an infinite violation. A warning is logged for each of them, and the history has how many there are. If as many solutions in a row as ``population_size`` fail, the evaluator does not work at all, so the last error is raised anyway.

With ``evaluation_timeout``, the evaluations that take longer are stopped and count as failures, with a ``TimeoutError``. It is the only way to stop a solution that hangs, because ``time_limit`` waits for the evaluations that have started. To be able to stop them, the solutions are evaluated in another process even with ``workers=1``.

There are some things to take into account:

- An infinite fitness is valid, and it is not a failure. A solution that violates the constraints can also have a fitness that is not a number, because it is not used.
- The solutions that fail are remembered like the others, so they are not evaluated again. If they could work in another moment, use ``cache_size=0``.
- If a process dies or takes too long with several solutions, all of them are evaluated again one by one, to discard only the wrong one.
- The errors of ``local_search`` are treated in the same way, but it does not have a maximum time. The errors of the other functions, such as ``repair``, always stop the algorithm.
- With islands, the maximum time can not be used, and the algorithm stops if one of their processes dies.
- Inside a daemonic process, such as the workers of Celery, it is not possible to start other processes. The solutions are evaluated in the current one, with a warning in the log.

Islands
=======

When the fitness is fast to calculate, most of the time is spent in the genetic algorithm itself, so ``workers`` does not help. In that case, long runs can be faster with :class:`Islands<mango_genetic.population.Islands>`, which evolves several smaller populations, each one in its own process. After some generations, the best individuals of each island are copied to the next one:

.. code-block:: python

    from mango_genetic.population import Islands

    config = GeneticConfig(
        objective="min",
        encoding=Real(length=20, lower=-5, upper=5),
        crossover="sbx",
        mutation=Polynomial(rate=0.5),
        population_size=50,
        workers=4,
        seed=42,
    )

    if __name__ == "__main__":
        islands = Islands(config, sphere, number=4, interval=10, migrants=2)
        islands.run()
        print(islands.best.fitness, islands.best.genes)

There are some things to take into account when using islands:

- ``population_size`` is the size of each island. Four islands of 50 individuals calculate as many solutions as one population of 200, and the results are usually similar.
- The result is the same with any number of ``workers``, and the requirements are the same as in the evaluation in several processes. The functions of the configuration, such as a custom crossover, also have to be defined in a module.
- With a high ``interval`` the islands are more independent. It keeps more diversity, but each island is a small population that converges slower.
- ``max_stagnation`` takes into account the best solution of all the islands, and it is checked after each exchange.
- ``max_evaluations`` is the total of all the islands. ``on_generation`` is called after each exchange, and it receives the islands.
- With several objectives, the solutions are in :attr:`pareto_front`. The hypervolume of all the islands together is in the history of the islands, and it is the one used by ``max_stagnation``.
- With ``backup``, the state of all the islands is saved in one file, after the exchange. To resume, use :meth:`Islands.load<mango_genetic.population.Islands.load>` in the same way as with a population.

The best operators depend on the problem, and it is not easy to know them before. With ``changes``, each island can have other ones. It has a dictionary for each island, with the parameters that are different from the configuration:

.. code-block:: python

    changes = [
        {},
        {"crossover": "blend"},
        {"mutation": Polynomial(rate=0.2, eta=50)},
        {"crossover": "mask", "population_size": 100},
    ]
    islands = Islands(config, sphere, changes=changes)
    islands.run()

    for island in islands.populations:
        print(island.config.crossover, island.best.fitness)

The good solutions of one island reach the others with the exchanges, so the result does not depend so much on one choice. Usually it is close to the best operators, but not better than using them in all the islands if they are known. The operators, including ``replacement`` and ``local_search``, ``population_size``, ``offspring_size``, ``avoid_duplicates`` and ``cache_size`` can be different. The other parameters are the same for all the islands, because the solutions have to be valid in any of them.
