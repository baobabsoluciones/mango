Mutation
----------

Although most of the mutation is controlled from the :class:`Individual<mango_genetic.individual.Individual` class, there is some control that can also be done from the :class:`Population<mango_genetic.population.Population`> class.

The parameter ``rate`` of the mutation is a number between 0 and 1, or ``gene-based`` or ``population-based`` to calculate it. The parameter ``adapt_every`` changes the rate through the generations.

Gene based mutation control
===========================

This control modifies the :attr:`mutation_rate` of each individual based on the number of genes the individuals have. It was proposed by Kenneth de Jong.

The mutation rate then will be calculated as follows:

.. math::

    mutation\_rate = \frac{1}{n}

being :math:`n` the number of genes the individual has.

This way the mutation rate will be inversely proportional to the number of genes the individual has.

Population based mutation control
=================================

This control modifies the :attr:`mutation_rate` of each individual based on the number of individuals the population has. It was proposed by Schaffer :cite:p:`schaffer1989study`.

The mutation rate then will be calculated as follows:

.. math::

    \text{mutation_rate} = \frac{1}{p^{0.9318} \cdot n^{0.4535}}

being :math:`p` the number of individuals the population has and :math:`n` the number of genes the individual has.


Adaptative mutation control
===========================

To control how the population is evolving and having a unit-less measure of the population we are using the coefficient of variation (CV), also known as Normalized Root-Mean-Square Deviation (NRMSD).

This coefficient is calculated as follows:

.. math::

    CV = \frac{\sigma}{|\mu|}

Where :math:`\\sigma` is the standard deviation and :math:`\\mu` is the mean of the population.

When the value of this coefficient decreases then the mutation rate is increased as it means the population is slowly converging towards one solution, where as if the value of the coefficient increases then the mutation rate is decreased as it means the population is diverging and we need to explore more the search space.

The parameter ``adapt_every`` controls after how many generations the mutation rate has to be modified based on the state of the coefficient.

That way we can control how the exploration and exploitation is done in the search space.

Mutation of real genes
======================

With the `real` encoding there are two mutations, which give a different value to the mutated gene:

- `uniform`: any value between the bounds. It explores more, but it hardly ever refines a good solution.
- `polynomial`: a value close to the current one, with the distribution used in NSGA-II :cite:p:`deb2002fast`. The parameter ``eta`` controls how close.

Mutation of permutations
========================

With the `permutation` encoding there are three mutations:

- `swap`: two genes exchange their positions.
- `insertion`: a gene moves to another position.
- `inversion`: the genes between two positions are reversed.

The mutation `auto` uses the three of them, more often the ones that work better. See :ref:`permutation-operators-label` to choose one.

Custom mutation
===============

Any other mutation can be used by giving a function when creating the population. It is called with a probability equal to the mutation rate, so it works with all the controls above. See :doc:`usage` for more information.
