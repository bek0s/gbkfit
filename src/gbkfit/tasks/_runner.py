"""
Running the tasks by name, as the programs that run them do (gbkfit-cli,
and `python -m gbkfit.tasks`; see __main__).
"""

import contextlib
import importlib
import inspect
import logging
import signal
import sys
import threading
import typing
from collections.abc import Callable, Generator, Mapping
from typing import Any, Literal

from gbkfit.config import (
    ConfigError, format_location, strict_mode, type_problem, union_members,
    user_problems)


__all__ = [
    'TASKS',
    'exit_on_user_errors',
    'run',
    'task_function'
]


_log = logging.getLogger(__name__)

# The tasks by name: their modules in gbkfit.tasks (imported when run)
# and their functions
TASKS = dict(
    eval=('eval', 'eval_'),
    fit=('fit', 'fit'),
    resume=('fit', 'resume'),
    bootstrap=('fit', 'bootstrap'),
    plot=('plot', 'plot'),
    migrate=('migrate', 'migrate'),
    project_create=('project', 'project_create'),
) | {name: ('prep', name) for name in (
    'prep_gauss_hermite_moments', 'prep_lsf_kmos3d', 'prep_lsf_muse',
    'prep_lsf_resolving_power', 'prep_pixel_brightness',
    'prep_pixel_moments', 'prep_pixel_spectra', 'prep_psf_casa_beams',
    'prep_psf_kmos3d', 'prep_psf_muse', 'prep_region_moments',
    'prep_region_spectra', 'prep_slit_spectra')}


def task_function(task: str) -> Callable[..., Any]:
    """
    Return the function of a task by name (see TASKS).

    Raises
    ------
    ValueError
        If the task is unknown.
    """
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}")
    module, name = TASKS[task]
    return getattr(importlib.import_module(f'gbkfit.tasks.{module}'), name)


def run(task: str, options: Mapping[str, Any], lenient: bool = False) -> Any:
    """
    Run a task by name with its arguments by name: strict about unknown
    options of configurations, sections and parameters, unless lenient
    (see strict_mode). A request to end the process (SIGTERM, e.g. of
    kill or of the time limit of a job of a cluster, or SIGHUP, of a
    closed terminal) exits at once (as a second Ctrl-C does: a fit
    keeps no result), so that the run of the task says it was
    interrupted (see gbkfit.outputs.RunWriter).

    Parameters
    ----------
    task : str
        The name of the task (see TASKS).
    options : Mapping
        The arguments of its function, by name.
    lenient : bool, optional
        Whether unknown names of configurations are warnings.

    Returns
    -------
    Any
        What the task returns (e.g. the files that prep wrote).

    Raises
    ------
    ValueError
        If the task is unknown.
    ConfigError
        If the options are not the arguments of the function of the
        task, or an option of choices (e.g. if_exists) is none of them.
    """
    function = task_function(task)
    try:
        bound = inspect.signature(function).bind(**options)
    except TypeError as e:
        raise ConfigError(f"invalid options of task {task}: {e}") from None
    # Of choices: another value would pick another branch quietly (the
    # options of other types fail where they are used)
    hints = typing.get_type_hints(function)
    for key, value in bound.arguments.items():
        type_ = hints.get(key)
        if (any(typing.get_origin(x) is Literal
                for x in union_members(type_))
                and (problem := type_problem(value, type_))):
            raise ConfigError(problem, [key])
    with strict_mode(not lenient), _exit_on_termination():
        return function(*bound.args, **bound.kwargs)


@contextlib.contextmanager
def exit_on_user_errors(verbose: bool) -> Generator[None]:
    """
    In the block, end the program (status 1) at an error that a user
    fixes, logged without a traceback (with one if verbose), one line
    per problem with the path in the configuration of the option that
    fixes it, if any: of a configuration (ConfigError), of what it is
    given (InputError, e.g. a header of a file of data), of files and
    folders (OSError, e.g. one not found, or an output directory that
    exists), or several of them together (see user_problems).
    """
    try:
        yield
    # Only these are certainly mistakes of the user; any other error may
    # be a bug, so it keeps its traceback, which ends with its path in
    # the configuration
    except Exception as e:
        problems = user_problems(e)
        if problems is None or verbose:
            raise
        for problem in problems:
            where = format_location(problem.path)
            _log.error(
                f"error: {where}: {problem.message}" if where
                else f"error: {problem.message}")
        sys.exit(1)


@contextlib.contextmanager
def _exit_on_termination() -> Generator[None]:
    """
    In the block, exit (SystemExit, status 128 + the signal) at SIGTERM
    and SIGHUP, which otherwise end the process at once, without its
    blocks finishing (only in the main thread, which receives the
    signals).
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def exit_(signum: int, frame: Any) -> None:
        _log.warning(f"{signal.Signals(signum).name}: stopping")
        sys.exit(128 + signum)

    # SIGHUP is not on Windows
    signums = [
        getattr(signal, name) for name in ('SIGTERM', 'SIGHUP')
        if hasattr(signal, name)]
    previous = {signum: signal.signal(signum, exit_) for signum in signums}
    try:
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
