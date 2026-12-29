"""
The setups and the runs that a worker keeps loaded for the next renders
of them (see load_setup and load_run).
"""

from gbkfit_server.errors import input_errors
from gbkfit_server.model import Options

from .context import RenderContext
from .loaded_setup import LoadedSetup, SetupParams
from .request import key_of
from .setup_source import OF_THE_FIT, SetupSource


__all__ = [
    'load_run',
    'load_setup',
    'run_key',
    'setup_key'
]


def setup_key(project: str, name: str, content: Options | None) -> str:
    """
    Return the key of a setup (see LoadedRenderRequest): of one that is
    edited, whatever its parameters are, and what is of its fit alone.
    """
    return key_of(
        'setup', project=project, name=name,
        content=None if content is None else {
            section: value for section, value in content.items()
            if section not in ('params', *OF_THE_FIT)})


def run_key(run: str) -> str:
    """Return the key of a run (see LoadedRenderRequest)."""
    return key_of('run', run=run)


def load_setup(
        context: RenderContext, project: str, name: str,
        content: Options | None
) -> tuple[LoadedSetup, SetupParams]:
    """
    Return a setup of a project, as it is saved, or as it is edited if
    its content is given, loaded unless the worker keeps it; and its
    parameters.

    Raises
    ------
    NotFound
        If there is no such project, or no such setup saved.
    Invalid
        If it has an error, the first of which it is.
    """
    return _loaded(
        context, setup_key(project, name, content),
        SetupSource.of_setup(context.workspace, project, name, content))


def load_run(
        context: RenderContext, run: str) -> tuple[LoadedSetup, SetupParams]:
    """
    Return the setup of a run at its best fit, loaded unless the worker
    keeps it; and its parameters.

    Raises
    ------
    NotFound
        If there is no such run.
    Invalid
        If it has no best fit yet, or an error.
    """
    return _loaded(
        context, run_key(run), SetupSource.of_run(context.workspace, run))


def _loaded(
        context: RenderContext, key: str, source: SetupSource
) -> tuple[LoadedSetup, SetupParams]:
    """Return a setup of a source, and its parameters."""
    with input_errors():
        loaded = context.loaded(key, lambda: LoadedSetup(source))
        return loaded, loaded.params(source)
