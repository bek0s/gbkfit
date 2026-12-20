"""
The tasks of GBKFIT: evaluate a configuration (eval), fit it (fit, and
resume or bootstrap a fit), plot a run of a fit (plot), prepare data
(prep), migrate configurations (migrate) and create a project
(project_create). Each is a function; those but migrate and
project_create write their outputs to a directory. Programs run them
in-process, or in a process of their own with `python -m gbkfit.tasks`
(see __main__).
"""

from . import _console, _runner
from ._console import *
from ._runner import *


__all__ = []
__all__ += _console.__all__
__all__ += _runner.__all__
