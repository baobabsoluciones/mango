Usage
--------

In this section of the documentation an small example of how to use the genetic algorithm (GA) module is given.

For the example we are going to use as the optimization objective the Ackley function (:meth:`ackley<mango.benchmark.optimization.ackley.ackley>`).

First we need to import the GA module and the Ackley function:

.. code-block:: python

    from mango.benchmark.optimization.ackley import ackley
    from mango_genetic.population import Population
    from mango_genetic.config import GeneticBaseConfig

Then we have to define the configuration that we are going to use in a `.cfg` file. We can write the following configuration to a file called `ackley.cfg`:

.. code-block:: ini

    [main]
    population_size         = 50
    max_generations         = 300
    optimization_objective  = min
    selection               = roulette
    crossover               = blend
    replacement             = elitist
    mutation_control        = static
    mutation_base_rate      = 0.2

    [individual]
    encoding        = real
    gene_length     = 100
    gene_min_value  = -32.768
    gene_max_value  = 32.768

    [crossover]
    blend_expansion   = 0.5

Then we can read the configuration:

.. code-block:: python

    config = GeneticBaseConfig('ackley.cfg')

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

Faster evaluation
=================

Most of the time of a genetic algorithm is usually spent calculating the fitness. There are two ways to make it faster, which can be combined.

**Evaluate all the solutions at once.** If the fitness can be calculated with array operations, implement :meth:`calculate_fitness_batch<mango_genetic.problem.Problem.calculate_fitness_batch>`. It receives a matrix with one solution in each row and returns one value for each of them:

.. code-block:: python

    class Sphere(Problem):
        def calculate_fitness(self, genes):
            return (genes**2).sum()

        def calculate_fitness_batch(self, genes):
            return (genes**2).sum(axis=1)

**Evaluate in several processes.** Set the parameter ``workers`` in the section ``main`` of the configuration. The result is the same as with one process. It pays off when calculating the fitness of one solution takes around 1 ms or more, as sending the solutions to the processes also takes time.

.. code-block:: ini

    [main]
    workers = 4

There are some things to take into account when using several processes:

- The function or the :class:`Problem<mango_genetic.problem.Problem>` has to be defined in a module, not inside another function, and on Windows and macOS the code that runs the genetic algorithm has to be inside ``if __name__ == "__main__":``.
- Each process has its own copy of the problem, so changes made to it or to the genes while calculating the fitness are lost.
- The fitness has to depend only on the genes. If it uses random numbers the results can not be reproduced.
