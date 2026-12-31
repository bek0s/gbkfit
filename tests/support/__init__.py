"""
What the tests share: the places of their data, and in the modules here,
models, components, fits and tasks for them to test.

The folder of the tests is on the path of Python (that of conftest.py),
so a test imports it as support.
"""

import importlib.util
import pathlib
import types


TESTS_DIR = pathlib.Path(__file__).parents[1]
DATA_DIR = TESTS_DIR / 'data'
GOLDEN_DIR = DATA_DIR / 'golden'
CONFIGS_DIR = DATA_DIR / 'configs'


def load_script(path: pathlib.Path) -> types.ModuleType:
    """Import a script of the data of the tests, by its path."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
