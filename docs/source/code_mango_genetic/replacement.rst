.. _replacement-label:

Replacement
-------------

Replacement is the process by which individuals in the current population are updated with new candidate solutions generated through crossover and mutation operations. This mechanism is fundamental to the algorithm's ability to maintain diversity, explore the solution space efficiently, and converge towards optimal or near-optimal solutions.

The choice of replacement strategy significantly influences the performance and behavior of genetic algorithms (GA). There are various replacement schemes, each with its own advantages and drawbacks. Common replacement strategies include generational replacement, steady-state replacement, and elitism, each catering to specific optimization requirements and population dynamics.

Understanding the dynamics of replacement involves a delicate balance between exploration and exploitation. On one hand, the algorithm needs to explore different regions of the solution space by introducing diverse individuals. On the other hand, it must exploit promising solutions by allowing them to survive and propagate through generations.

Replacement processes
=====================

In mango there are several replacement processes implemented that can be used.

Random replacement
~~~~~~~~~~~~~~~~~~

In this replacement process the population of the next generation is randomly selected among the current generation and the children.

It is implemented on the :meth:`random_replacement<mango_genetic.population.Population._random_replacement>` method.

Offspring replacement
~~~~~~~~~~~~~~~~~~~~~

In this replacement process the population of the next generation is composed by the children only.

It is implemented on the :meth:`offspring_replacement<mango_genetic.population.Population._offspring_replacement>` method.

Elitism replacement
~~~~~~~~~~~~~~~~~~~

In this replacement process the population of the next generation is composed by the best individuals of the current generation and the children.

It is implemented on the :meth:`elitism_replacement<mango_genetic.population.Population._elitist_replacement>` method.

Diversity replacement
~~~~~~~~~~~~~~~~~~~~~

With the elitist replacement the population fills soon with small variations of the best solution, and then the crossover can not create anything new. In this replacement process, proposed by :cite:`vidal2012hybrid` for vehicle routing problems, an individual survives if it is good or if it is different from the others.

The individuals of the current generation and the children are removed one by one until there are as many as ``population_size``. Each time, the one with the highest value of this score is removed:

.. math::

    score_i = r^{fitness}_i + \left(1 - \frac{elite}{n}\right) r^{diversity}_i

where :math:`n` is the number of individuals left, :math:`r^{fitness}_i` is the position of the individual from best to worst fitness and :math:`r^{diversity}_i` is its position from the most different to the most similar to the others. The diversity is the average distance to the most similar individuals. The best ``elite`` individuals are never removed.

To use it, set the parameter ``replacement`` of the configuration to ``"diversity"``, or to a ``Diversity`` object:

.. code-block:: python

    from mango_genetic.config import Diversity

    config = GeneticConfig(
        encoding=Permutation(length=60),
        crossover="auto",
        replacement=Diversity(distance="edges"),
        ...
    )

The parameters are:

- **distance**: How two individuals are compared. With ``genes``, the default, it is the average difference of the genes in the same position. With ``edges``, only for permutations, it is the share of genes that are not next to each other in the other individual. Use ``edges`` if the solution is a route and ``genes`` if the position is important, as in most of the schedules and assignments.
- **elite**: 4 by default.
- **neighbours**: Number of similar individuals used to calculate the diversity, 5 by default.

The right distance is important: in the traveling salesman problem the results are clearly better than with the elitist replacement with ``edges``, and no better with ``genes``.

It takes more time in each generation, about 10 milliseconds with 100 individuals of 100 genes, and it converges more slowly. It is a good choice when evaluating a solution is slow or there are many generations. If the evaluation is very fast, compare it with an elitist replacement with the same ``time_limit``.

It is implemented on the :meth:`diversity_replacement<mango_genetic.population.Population._diversity_replacement>` method.

Elitist stochastic replacement
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In this replacement process the population of the next generation is selected randomly from the current generation and the children, but every individual has a probability of being selected proportional to its fitness.

The probability of being selected is calculated in the same method as the one used on the :ref:`roulette-wheel-selection-label`.

It is implemented on the :meth:`elistist_stochastic_replacement<mango_genetic.population.Population._elitist_stochastic_replacement>` method.

Avoiding duplicates
===================

With binary, integer or permutation encodings it is common that a child has exactly the same genes as another individual. As good individuals are the ones that survive, the population can fill with copies of the best one and the algorithm stops too early because of the lack of diversity.

To prevent it, the parameter ``avoid_duplicates`` is true by default: the offspring with the same genes as an individual of the population, or as another child, are discarded before the replacement. As the individuals are always different, the algorithm does not stop because of the lack of diversity, so it is convenient to set ``max_stagnation`` or ``time_limit``.

It is not used with the offspring replacement, as there may not be enough different children to complete the population.

It is implemented on the :meth:`discard_duplicates<mango_genetic.population.Population._discard_duplicates>` method.
