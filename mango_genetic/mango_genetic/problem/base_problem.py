from abc import abstractmethod, ABC

import numpy as np


class Problem(ABC):
    """
    Abstract base class for defining optimization problems in genetic algorithms.

    This class provides the interface for implementing fitness functions that
    can be used with genetic algorithms. Subclasses must implement the
    calculate_fitness method to define how solutions are evaluated.

    The class can be used as a callable object, making it compatible with
    genetic algorithm evaluators that expect function-like interfaces.
    """

    def __init__(self):
        """
        Initialize the problem instance.

        Override this method in subclasses to load any initial data or
        configuration needed for the problem to calculate fitness values.
        This is where you would typically load datasets, set parameters,
        or perform other initialization tasks specific to your problem.
        """
        pass

    @abstractmethod
    def calculate_fitness(self, x: np.array) -> float:
        """
        Calculate the fitness value for a given solution.

        This abstract method must be implemented by subclasses to define
        how solutions are evaluated. The fitness value represents how well
        a solution performs according to the optimization objective.

        :param x: Solution vector to evaluate
        :type x: numpy.ndarray
        :return: Fitness value of the solution, or a sequence with the value of each
            objective if there are several. It can also be an Evaluation, to store more
            information about the solution
        :rtype: Union[float, Sequence[float], Evaluation]

        Raises:
            NotImplementedError: This method must be implemented by subclasses
        """
        raise NotImplementedError

    def calculate_fitness_batch(self, x: np.array) -> np.array:
        """
        Calculate the fitness value of several solutions at once.

        Implementing this method in a subclass is optional. When it is implemented the
        genetic algorithm uses it instead of calculate_fitness, which is much faster
        if the calculation can be done with array operations.

        :param x: Matrix with one solution in each row
        :type x: numpy.ndarray
        :return: Fitness value of each solution. If there are several objectives, a
            matrix with one solution in each row and one objective in each column. It
            can also be an Evaluation with them and the data of each solution
        :rtype: Union[numpy.ndarray, Evaluation]

        Example:
            >>> class Sphere(Problem):
            ...     def calculate_fitness(self, x):
            ...         return (x**2).sum()
            ...
            ...     def calculate_fitness_batch(self, x):
            ...         return (x**2).sum(axis=1)
        """
        return np.array([self.calculate_fitness(solution) for solution in x])

    def calculate_violation(self, x: np.array) -> float:
        """
        Calculate how much a solution violates the constraints of the problem.

        Implementing this method in a subclass is optional. When it is implemented, the
        genetic algorithm prefers any feasible solution to an infeasible one, the
        lowest violation between two infeasible solutions, and the best fitness between
        two feasible ones. The fitness does not need any penalty.

        :param x: Solution vector to evaluate
        :type x: numpy.ndarray
        :return: Total violation of the constraints. The solution is feasible if it is 0
            or less. It can also be a dictionary with the name and the violation of each
            constraint, which are added without the negative ones
        :rtype: Union[float, dict]

        Example:
            >>> class Knapsack(Problem):
            ...     def calculate_fitness(self, x):
            ...         return x @ values
            ...
            ...     def calculate_violation(self, x):
            ...         return max(0, x @ weights - capacity)
        """
        return 0.0

    def calculate_violation_batch(self, x: np.array) -> np.array:
        """
        Calculate the violation of the constraints of several solutions at once.

        Implementing this method in a subclass is optional. When it is implemented the
        genetic algorithm uses it instead of calculate_violation.

        :param x: Matrix with one solution in each row
        :type x: numpy.ndarray
        :return: Total violation of each solution, or dictionary with the name of each
            constraint and an array with its violation in each solution
        :rtype: Union[numpy.ndarray, dict]
        """
        return np.array([self.calculate_violation(solution) for solution in x])

    def has_violation(self) -> bool:
        """
        Check if the subclass has constraints.

        :return: True if calculate_violation or calculate_violation_batch are
            implemented, False otherwise
        :rtype: bool
        """
        method = type(self).calculate_violation
        return method is not Problem.calculate_violation or self.has_batch_violation()

    def has_batch_violation(self) -> bool:
        """
        Check if the subclass implements calculate_violation_batch.

        :return: True if the method is implemented, False otherwise
        :rtype: bool
        """
        method = type(self).calculate_violation_batch
        return method is not Problem.calculate_violation_batch

    def has_batch_fitness(self) -> bool:
        """
        Check if the subclass implements calculate_fitness_batch.

        :return: True if the method is implemented, False otherwise
        :rtype: bool
        """
        method = type(self).calculate_fitness_batch
        return method is not Problem.calculate_fitness_batch

    def __call__(self, x):
        """
        Make the problem instance callable like a function.

        Allows the problem instance to be used directly as a function,
        delegating to the calculate_fitness method. This makes the class
        compatible with genetic algorithm evaluators that expect function-like interfaces.

        :param x: Solution vector to evaluate
        :type x: numpy.ndarray
        :return: Fitness value of the solution
        :rtype: float

        Example:
            >>> problem = MyProblem()
            >>> fitness = problem(solution_vector)  # Equivalent to problem.calculate_fitness(solution_vector)
        """
        return self.calculate_fitness(x)
