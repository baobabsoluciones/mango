Stop conditions
-----------------

The following conditions will cause the algorithm to stop:

- ``max_generations``: the maximum number of generations set up by the configuration (``max_generations``) is reached.
- ``time_limit``: the run takes longer than ``time_limit`` seconds. It is checked before each evaluation, but the evaluations that have started are not interrupted, so the total time can exceed the limit by the duration of one of them, or of the whole call with :meth:`calculate_fitness_batch<mango_genetic.problem.Problem.calculate_fitness_batch>`. It is only active if it is set.
- ``max_evaluations``: the number of solutions evaluated since the beginning reaches ``max_evaluations``. The solutions whose fitness was already known do not count. It is only active if it is set, and it is a fair way to compare different configurations.
- ``target_fitness``: the best solution is feasible and its fitness is ``target_fitness`` or better. It is only active if it is set.
- ``stagnation``: the best solution does not improve during ``max_stagnation`` generations in a row. With several objectives, the hypervolume does not improve at least 0.01 %. It is only active if it is set.
- ``diversity``: all the individuals, or all but one, have the same genes, or it is not possible to select parents with different genes. With ``avoid_duplicates``, which is the default, it hardly ever happens, as the new individuals always have different genes. To stop when the algorithm no longer improves, use ``max_stagnation``.
- ``cancelled``: the method :meth:`cancel<mango_genetic.population.Population.cancel>` is called, for example from the function ``on_generation``. The current generation is completed.

When the algorithm stops, the name of the condition is available in :attr:`stop_reason` and the best individual in :attr:`best`:

.. code-block:: python

    population.run()
    print(population.stop_reason, population.best.fitness)

When the time limit, or the maximum number of evaluations, is reached in the middle of a generation, the children that are not evaluated yet are discarded and the rest of the generation is completed. If it is reached in the first population, :attr:`best` is the best of the solutions evaluated, and the rest are evaluated if the algorithm continues later.

.. note::
    In previous versions the diversity condition compared the fitness values instead of the genes, so the algorithm could stop with very different individuals.

.. note::
    In previous versions the diversity condition raised a :class:`GeneticDiversity<mango_genetic.shared.exceptions.GeneticDiversity>` exception. Now :meth:`run<mango_genetic.population.Population.run>` finishes normally.
