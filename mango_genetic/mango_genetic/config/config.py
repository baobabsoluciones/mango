from configparser import ConfigParser

from mango.config import BaseConfig, ConfigParameter

from mango_genetic.const import (
    INDIVIDUAL_ENCODINGS,
    SELECTION_METHODS,
    CROSSOVER_METHODS,
    REPLACEMENT_METHODS,
    MUTATION_CONTROL_METHODS,
    PERMUTATION_MUTATION_METHODS,
)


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
            ConfigParameter("optimization_objective", str, validate=["max", "min"]),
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
        ],
        "individual": [
            ConfigParameter("encoding", str, validate=INDIVIDUAL_ENCODINGS),
            ConfigParameter("gene_length", int, default=0),
            ConfigParameter("gene_min_value", float),
            ConfigParameter("gene_max_value", float),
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
                parameter that is present in the file, has an invalid value
        """
        super().__init__(filename, self._get_params(filename))
        self._check_optional_params()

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
