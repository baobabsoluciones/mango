from configparser import ConfigParser
from typing import Union

import numpy as np
from mango.config import BaseConfig, ConfigParameter

from mango_genetic.const import (
    INDIVIDUAL_ENCODINGS,
    SELECTION_METHODS,
    CROSSOVER_METHODS,
    REPLACEMENT_METHODS,
    MUTATION_CONTROL_METHODS,
    PERMUTATION_MUTATION_METHODS,
    REAL_MUTATION_METHODS,
)


class BoundParameter(ConfigParameter):
    """
    Parameter with a bound of the genes: one value, or a list with one for each gene.

    :param name: Name of the parameter
    :type name: str
    """

    def __init__(self, name: str):
        super().__init__(name, float)

    def parse(
        self, section: str, config_parser: ConfigParser
    ) -> Union[float, np.ndarray]:
        """
        Read the values of the parameter, separated by spaces or line breaks.

        :param section: Section name in the configuration file
        :type section: str
        :param config_parser: Parser with the content of the file
        :type config_parser: ConfigParser
        :return: A number if there is only one value, or a read-only array
        :rtype: Union[float, numpy.ndarray]
        :raises ValueError: If any of the values is not a number
        """
        values = config_parser.get(section, self.name).split()
        if len(values) <= 1:
            return super().parse(section, config_parser)
        try:
            bounds = np.array([float(value) for value in values])
        except ValueError as error:
            raise ValueError(
                f"The value for config parameter {self.name} is not valid. {error}"
            ) from error
        bounds.setflags(write=False)
        return bounds


class ObjectiveParameter(ConfigParameter):
    """
    Parameter with the direction of the optimization, or a list with one for each
    objective.

    :param name: Name of the parameter
    :type name: str
    """

    def __init__(self, name: str):
        super().__init__(name, str, validate=["max", "min"])

    def parse(self, section: str, config_parser: ConfigParser) -> Union[str, tuple]:
        """
        Read the directions of the objectives, separated by spaces.

        :param section: Section name in the configuration file
        :type section: str
        :param config_parser: Parser with the content of the file
        :type config_parser: ConfigParser
        :return: The direction if there is only one objective, or a tuple with the
            direction of each objective
        :rtype: Union[str, tuple]
        :raises ValueError: If any of the values is not max or min
        """
        values = config_parser.get(section, self.name).split()
        if len(values) <= 1:
            return super().parse(section, config_parser)
        for value in values:
            if value not in self.validate:
                raise ValueError(
                    f"The value for config parameter {self.name} is not valid. "
                    f"Each objective must be one of the following: {self.validate}"
                )
        return tuple(values)


class GeneticBaseConfig(BaseConfig):
    """
    Configuration class for genetic algorithm parameters.

    This class extends BaseConfig to provide configuration management for genetic
    algorithms. It defines all the necessary parameters for population initialization,
    selection methods, crossover operations, mutation strategies, and replacement
    mechanisms.

    The configuration is organized into logical groups:
    - main: Core algorithm parameters (population size, generations, objectives)
    - individual: Individual encoding and gene parameters
    - selection: Selection method specific parameters
    - crossover: Crossover operation parameters
    - mutation: Mutation strategy parameters
    - local_search: When the local search is applied, and to how many individuals

    :param filename: Path to the configuration file
    :type filename: str
    """

    __params = {
        "main": [
            ConfigParameter("population_size", int, 100),
            ConfigParameter("max_generations", int, 500),
            ObjectiveParameter("optimization_objective"),
            ConfigParameter("selection", str, validate=SELECTION_METHODS),
            ConfigParameter("crossover", str, validate=CROSSOVER_METHODS),
            ConfigParameter("replacement", str, validate=REPLACEMENT_METHODS),
            ConfigParameter(
                "mutation_control",
                str,
                validate=MUTATION_CONTROL_METHODS,
                default="none",
            ),
            ConfigParameter(
                "mutation_base_rate",
                float,
                0.1,
                min_value=0,
                max_value=1,
            ),
            ConfigParameter("seed", int, -1, required=False),
            ConfigParameter("time_limit", float, 0.0, required=False, min_value=0),
            ConfigParameter("max_stagnation", int, 0, required=False, min_value=0),
            ConfigParameter("workers", int, 1, required=False, min_value=1),
            ConfigParameter("avoid_duplicates", bool, False, required=False),
            ConfigParameter("log_interval", int, 0, required=False, min_value=0),
        ],
        "individual": [
            ConfigParameter("encoding", str, validate=INDIVIDUAL_ENCODINGS),
            ConfigParameter("gene_length", int, default=0),
            BoundParameter("gene_min_value"),
            BoundParameter("gene_max_value"),
        ],
        "selection": [
            ConfigParameter("elitism_size", int, 20),
            ConfigParameter("tournament_size", int, 2),
            ConfigParameter(
                "rank_pressure",
                float,
                2.0,
                min_value=1.0,
                max_value=2.0,
            ),
        ],
        "crossover": [
            ConfigParameter("offspring_size", int, 100, required=False, min_value=1),
            ConfigParameter("blend_expansion", float, 0.1),
            ConfigParameter("sbx_eta", float, 15.0, required=False, min_value=0),
        ],
        "mutation": [
            ConfigParameter("generation_adaptative", int, default=10),
            ConfigParameter(
                "permutation_mutation",
                str,
                default="inversion",
                validate=PERMUTATION_MUTATION_METHODS,
                required=False,
            ),
            ConfigParameter(
                "real_mutation",
                str,
                default="uniform",
                validate=REAL_MUTATION_METHODS,
                required=False,
            ),
            ConfigParameter("polynomial_eta", float, 20.0, required=False, min_value=0),
        ],
        "local_search": [
            ConfigParameter("local_search_size", int, 1, required=False, min_value=1),
            ConfigParameter(
                "local_search_interval", int, 1, required=False, min_value=1
            ),
        ],
    }

    def __init__(self, filename):
        """
        Initialize the genetic algorithm configuration.

        Loads configuration parameters from the specified file and validates
        them according to the defined parameter schema.

        :param filename: Path to the configuration file containing genetic algorithm parameters
        :type filename: str

        Raises:
            ValueError: If a parameter without a default value, or an optional
                parameter that is present in the file, has an invalid value, or if the
                bounds of the genes are not consistent
        """
        super().__init__(filename, self._get_params(filename))
        self._check_optional_params()
        self._check_bounds()

    @staticmethod
    def _read_file(filename) -> ConfigParser:
        """
        Read the configuration file without validating its values.

        :param filename: Path to the configuration file
        :type filename: str
        :return: Parser with the content of the file, empty if it does not exist
        :rtype: ConfigParser
        """
        parser = ConfigParser()
        parser.optionxform = lambda option: option
        parser.read(filename)
        return parser

    def _get_params(self, filename) -> dict:
        """
        Get the parameters that apply to the encoding of the file.

        The genes of a permutation go from 0 to gene_length - 1, so the parameters
        with their bounds are not needed and are ignored.

        :param filename: Path to the configuration file
        :type filename: str
        :return: Parameters of each section
        :rtype: dict
        """
        encoding = self._read_file(filename).get(
            "individual", "encoding", fallback=None
        )
        if encoding != "permutation":
            return self.__params

        params = dict(self.__params)
        params["individual"] = [
            param
            for param in params["individual"]
            if param.name not in ("gene_min_value", "gene_max_value")
        ]
        return params

    def _check_optional_params(self):
        """
        Check that the optional parameters present in the file are valid.

        The base class ignores optional parameters with an invalid value, so a
        mistake in one of them would go unnoticed.

        :raises ValueError: If any of the values is not valid
        """
        parser = self._read_file(self.file_name)
        for section, params in self.__params.items():
            for param in params:
                if not param.required and parser.has_option(section, param.name):
                    param.parse(section, parser)

    def _check_bounds(self):
        """
        Check that the bounds of the genes are consistent.

        :raises ValueError: If there is a list of bounds without one value for each
            gene, or a minimum is greater than its maximum
        """
        if self("encoding") == "permutation":
            return

        gene_length = self("gene_length")
        min_value, max_value = self("gene_min_value"), self("gene_max_value")
        for name, bound in [
            ("gene_min_value", min_value),
            ("gene_max_value", max_value),
        ]:
            if np.ndim(bound) > 0 and len(bound) != gene_length:
                raise ValueError(
                    f"{name} has {len(bound)} values, but it should have one value or "
                    f"gene_length ({gene_length})"
                )
        if np.any(np.greater(min_value, max_value)):
            raise ValueError("gene_min_value can not be greater than gene_max_value")
