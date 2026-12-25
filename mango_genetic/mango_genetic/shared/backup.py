import json
import os
from pathlib import Path
from typing import Any, Dict, Tuple, Union
from zipfile import BadZipFile

import numpy as np

BACKUP_VERSION = 1


def _to_json(value: Any) -> Any:
    """
    Convert an object of numpy to one that can be written in JSON.

    :param value: Object to convert
    :type value: Any
    :return: Number, text or list
    :rtype: Any
    :raises TypeError: If it is not an object of numpy
    """
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not supported")


def write_backup(
    path: Union[str, os.PathLike], state: dict, arrays: Dict[str, np.ndarray]
):
    """
    Write the state of a genetic algorithm to a file.

    The file is replaced only when the new one is complete, so there is always a valid
    one even if the process is interrupted while writing.

    :param path: Path to the file. Its folder is created if it does not exist
    :type path: Union[str, os.PathLike]
    :param state: Values that can be converted to JSON
    :type state: dict
    :param arrays: Arrays of numbers
    :type arrays: Dict[str, numpy.ndarray]
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        text = json.dumps({"version": BACKUP_VERSION, **state}, default=_to_json)
    except TypeError as error:
        raise TypeError(
            f"The data of the individuals can not be saved. It can only have numbers, "
            f"text, lists, dictionaries and arrays: {error}"
        ) from error
    try:
        with open(temporary, "wb") as file:
            np.savez(file, state=np.array(text), **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_backup(
    path: Union[str, os.PathLike],
) -> Tuple[dict, Dict[str, np.ndarray]]:
    """
    Read a file written with write_backup.

    The file only has numbers and text, so reading it never runs any code.

    :param path: Path to the file
    :type path: Union[str, os.PathLike]
    :return: The values and the arrays
    :rtype: Tuple[dict, Dict[str, numpy.ndarray]]
    :raises FileNotFoundError: If the file does not exist
    :raises ValueError: If the file is not a backup, or it is from another version
    """
    try:
        with open(path, "rb") as file, np.load(file, allow_pickle=False) as content:
            arrays = {name: content[name] for name in content.files}
        state = json.loads(arrays.pop("state").item())
        version = state.pop("version")
    except (ValueError, KeyError, TypeError, AttributeError, EOFError, BadZipFile) as e:
        raise ValueError(f"{path} is not a backup of a genetic algorithm") from e
    if version != BACKUP_VERSION:
        raise ValueError(
            f"{path} has the version {version} of the backups, but only the version "
            f"{BACKUP_VERSION} can be read"
        )
    return state, arrays
