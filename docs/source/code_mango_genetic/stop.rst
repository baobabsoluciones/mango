Stop conditions
-----------------

The following conditions will cause the algorithm to stop:

- ``max_generations``: the maximum number of generations set up by the configuration (:attr:`max_generations`) is reached.
- ``time_limit``: the run takes longer than :attr:`time_limit` seconds. It is checked between generations, so the total time can exceed the limit by the duration of one generation. It is only active if it is set.
- ``stagnation``: the best solution does not improve during :attr:`max_stagnation` generations in a row. It is only active if it is set.
- ``diversity``: all the individuals, or all but one, have the same fitness value, or it is not possible to select parents with different genes. With :attr:`avoid_duplicates` the fitness values are not checked, as the individuals are always different.

When the algorithm stops, the name of the condition is available in :attr:`stop_reason` and the best individual in :attr:`best`:

.. code-block:: python

    population.run()
    print(population.stop_reason, population.best.fitness)

.. note::
    The diversity condition has to be improved upon as two individuals with the same fitness value or phenotype does not mean they have the same genes or genotype so the genetic diversity does not have to be in danger.

.. note::
    In previous versions the diversity condition raised a :class:`GeneticDiversity<mango_genetic.shared.exceptions.GeneticDiversity>` exception. Now :meth:`run<mango_genetic.population.Population.run>` finishes normally.
