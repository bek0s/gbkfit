"""
The server: what works for its clients as long as it runs, which the API
serves (see api).
"""

import asyncio
import contextlib
import os
import uuid
from collections.abc import AsyncGenerator, Iterable
from importlib.metadata import version
from typing import Annotated, Any, Literal

from pydantic import Field

from gbkfit_server.background import Repeated
from gbkfit_server.describe.descriptions import Descriptions
from gbkfit_server.describe.galaxies import Galaxies
from gbkfit_server.describe.lenses import Lenses
from gbkfit_server.describe.observations import Observations
from gbkfit_server.describe.setups import Setups
from gbkfit_server.errors import Invalid
from gbkfit_server.events import Events
from gbkfit_server.model import Model
from gbkfit_server.preferences import (
    Preferences,
    PreferencesChanged,
    PreferencesFile,
)
from gbkfit_server.processes.memory import return_memory
from gbkfit_server.rendering.evaluations import Evaluations
from gbkfit_server.rendering.pool import (
    Render,
    RenderChanged,
    Renderer,
    RenderPool,
)
from gbkfit_server.runs.control import RunControl
from gbkfit_server.runs.details import Details
from gbkfit_server.runs.executor import Executor
from gbkfit_server.runs.exports import Exports
from gbkfit_server.runs.known import KnownRuns
from gbkfit_server.runs.models import (
    ProgressChanged,
    Run,
    RunChanged,
    RunDeleted,
)
from gbkfit_server.runs.preparations import (
    Preparation,
    PreparationChanged,
    Preparations,
)
from gbkfit_server.runs.recipes import Recipes
from gbkfit_server.settings import Limits
from gbkfit_server.views.datasets import Datasets
from gbkfit_server.views.instruments import Responses
from gbkfit_server.workspace.changes import ProjectChanged
from gbkfit_server.workspace.overview import Overviews
from gbkfit_server.workspace.setup_lines import SetupLines
from gbkfit_server.workspace.workspace import Workspace


__all__ = [
    'Server',
    'ServerEvent',
    'ServerIdentity',
    'Snapshot',
    'WorkspaceFolder'
]


class WorkspaceFolder(Model):
    """The folder that the server serves."""
    folder: str
    """Its path, absolute."""
    name: str
    is_project: bool
    """Whether it is itself a project ('.'), its only one."""


class ServerIdentity(Model):
    """Which server this is, and what it serves."""
    name: str
    version: str
    instance: str
    """Another one at each start of the server."""
    workspace: WorkspaceFolder
    pages: tuple[str, ...]
    """The names of the pages, each served at /<name>/."""


class Snapshot(Model):
    """The first event of a connection: all that the others change."""
    type: Literal['snapshot'] = 'snapshot'
    server: ServerIdentity
    renders: tuple[Render, ...]
    preparations: tuple[Preparation, ...]
    runs: tuple[Run, ...]
    """
    Those that wait or are going, of this server and of the projects
    whose runs were asked for; and the last 8 that ended since it
    started, for the list of a page that is opened after them.
    """
    preferences: Preferences | None
    """null: their file cannot be read, and `/preferences` says why."""


type ServerEvent = Annotated[
    Snapshot | RenderChanged | PreparationChanged | RunChanged | RunDeleted
    | ProgressChanged | ProjectChanged | PreferencesChanged,
    Field(discriminator='type')]


class Server:
    """
    What works for the clients of a folder: its workspace, and what
    describes, draws, renders, runs and follows what is in it.

    Parameters
    ----------
    root : str
        The folder (see Workspace).
    executor : Executor
        What runs the fits and the preparations.
    preferences : PreferencesFile, optional
        The preferences of the user; by default those in their folder
        (see PreferencesFile).
    renders : Renderer, optional
        What renders; by default a pool of workers (see RenderPool), on
        the device that the user prefers.
    limits : Limits, optional
        How much it uses.

    Attributes
    ----------
    workspace : Workspace
    overviews : Overviews
    events : Events
    preparations : Preparations
    runs : KnownRuns
    control : RunControl
    details : Details
    responses : Responses
    descriptions : Descriptions
    datasets : Datasets
    galaxies : Galaxies
    lenses : Lenses
    observations : Observations
    setups : Setups
    recipes : Recipes
    exports : Exports
    renders : Renderer
    evaluations : Evaluations
    preferences : PreferencesFile
    """

    def __init__(
            self, root: str, executor: Executor,
            preferences: PreferencesFile | None = None,
            renders: Renderer | None = None,
            limits: Limits = Limits()
    ):
        self._limits = limits
        self._instance = uuid.uuid4().hex
        # That of the clients, while it runs
        self._loop: asyncio.AbstractEventLoop | None = None
        self.workspace = Workspace(root, self._project_changed)
        self.overviews = Overviews(self.workspace)
        self.events = Events()
        self.preparations = Preparations(
            self.workspace, executor, self.events)
        self.preferences = preferences if preferences is not None \
            else PreferencesFile()
        self.renders: Renderer = renders if renders is not None \
            else RenderPool(
                self.workspace, self.events, self._pictures_driver,
                limits.renders, limits.quick, limits.model_life)
        self.runs = KnownRuns(self.workspace, self.events)
        self.control = RunControl(
            self.workspace, executor, self.runs, self.renders.close_models)
        self.details = Details(self.workspace, self.runs)
        self.responses = Responses(self.workspace)
        self.descriptions = Descriptions(self.workspace)
        self.datasets = Datasets(self.workspace)
        lines = SetupLines()
        self.galaxies = Galaxies(self.workspace, lines)
        self.lenses = Lenses(self.workspace)
        self.observations = Observations(self.workspace, lines)
        self.setups = Setups(self.workspace)
        self.recipes = Recipes(self.workspace, self.runs)
        self.exports = Exports(self.workspace)
        self.evaluations = Evaluations(
            self.workspace, self.renders, limits.cube_bytes)

    def identity(self, pages: Iterable[str]) -> ServerIdentity:
        """
        Return which server this is, with the names of the pages that
        are served with it.
        """
        folder = self.workspace.root
        return ServerIdentity(
            name='gbkfit-server', version=version('gbkfit-server'),
            instance=self._instance,
            workspace=WorkspaceFolder(
                folder=folder, name=os.path.basename(folder) or folder,
                is_project=self.workspace.is_project),
            pages=tuple(pages))

    def snapshot(self, pages: Iterable[str]) -> Snapshot:
        """
        Return all that the events change, as it is now (pages: see
        identity).
        """
        try:
            preferences = self.preferences.read()
        except Invalid:
            preferences = None
        return Snapshot(
            server=self.identity(pages), renders=self.renders.running(),
            preparations=self.preparations.all(),
            runs=self.runs.going_and_ended(), preferences=preferences)

    def _pictures_driver(self) -> dict[str, Any] | None:
        """
        Return the driver of the renders that the user prefers (the
        preference 'pictures', e.g. {type: cuda, device: 1}); None if
        they prefer none, or their preferences cannot be read.
        """
        try:
            driver = self.preferences.read().values.get('pictures')
        except Invalid:
            return None
        known = isinstance(driver, dict) and driver.get('type') in (
            'host', 'cuda')
        return driver if known else None

    @contextlib.asynccontextmanager
    async def running(self) -> AsyncGenerator[None]:
        """
        In the block, run what works beside the requests: what renders,
        what follows the runs, the runs, the preparations, and what
        releases what nothing uses. Each ends with the block, the last
        first, even if another fails to.
        """
        self._loop = asyncio.get_running_loop()
        async with contextlib.AsyncExitStack() as stack:
            for part in (
                    self.renders, self.runs, self.control,
                    self.preparations,
                    Repeated(
                        self._release, self._limits.look,
                        "releasing what nothing uses")):
                await stack.enter_async_context(part)
            yield

    def _project_changed(self, event: ProjectChanged) -> None:
        """
        Tell the clients that a project was written in, whichever thread
        did.
        """
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self.events.publish, event)

    async def _release(self) -> None:
        """Release what nothing uses."""
        self.evaluations.release(self._limits.unused)
        await self.renders.release(self._limits.unused)
        return_memory()
