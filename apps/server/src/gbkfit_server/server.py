"""
The server: what works for its clients as long as it runs, which the API
serves (see api).
"""

import asyncio
import contextlib
import functools
import os
import uuid
from collections.abc import AsyncGenerator, Iterable
from importlib.metadata import version
from typing import Annotated, Literal

from pydantic import Field

from gbkfit_server.background import Repeated
from gbkfit_server.describe.checks import Checker
from gbkfit_server.describe.dataset_checks import DatasetCheck, check_dataset
from gbkfit_server.describe.descriptions import Descriptions
from gbkfit_server.describe.setup_checks import SetupCheck, check_setup
from gbkfit_server.errors import Invalid
from gbkfit_server.evaluation import subjects
from gbkfit_server.evaluation.evaluations import Evaluations
from gbkfit_server.events import Events
from gbkfit_server.limits import ServerLimits
from gbkfit_server.model import DeviceDriver, Model
from gbkfit_server.preferences import (
    Preferences,
    PreferencesChanged,
    PreferencesFile,
)
from gbkfit_server.processes.memory import return_memory
from gbkfit_server.recipes.exports import Exports
from gbkfit_server.recipes.recipes import Recipes
from gbkfit_server.rendering.pool import (
    Render,
    RenderChanged,
    Renderer,
    RenderPool,
)
from gbkfit_server.rendering.worker import start_worker
from gbkfit_server.runs.control import RunControl
from gbkfit_server.runs.details import Details
from gbkfit_server.runs.known import KnownRuns
from gbkfit_server.runs.models import (
    ProgressChanged,
    Run,
    RunChanged,
    RunDeleted,
)
from gbkfit_server.tasks.executor import Executor
from gbkfit_server.tasks.jobs import Jobs
from gbkfit_server.tasks.preparations import (
    Preparation,
    PreparationChanged,
    Preparations,
)
from gbkfit_server.views.datasets import Thumbnails
from gbkfit_server.workspace.changes import ProjectChange, ProjectChanged
from gbkfit_server.workspace.overview import Overviews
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
    path: str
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
    order: int
    """What is told next has a higher one."""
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
    renders : Renderer, optional
        What renders; by default a pool of workers (see RenderPool), on
        the device that the user prefers.
    limits : ServerLimits, optional
        How much it uses, and how often it looks.

    Attributes
    ----------
    workspace : Workspace
    overviews : Overviews
    events : Events
    jobs : Jobs
    preparations : Preparations
    runs : KnownRuns
    control : RunControl
    details : Details
    descriptions : Descriptions
    setup_checks : Checker
    dataset_checks : Checker
    thumbnails : Thumbnails
    recipes : Recipes
    exports : Exports
    renders : Renderer
    evaluations : Evaluations
    preferences : PreferencesFile
    """

    def __init__(
            self, root: str, executor: Executor,
            renders: Renderer | None = None,
            limits: ServerLimits = ServerLimits()
    ):
        self._limits = limits
        self._instance = uuid.uuid4().hex
        # That of the clients, while it runs
        self._loop: asyncio.AbstractEventLoop | None = None
        self.workspace = Workspace(root, self._project_changed)
        self.overviews = Overviews(self.workspace)
        self.events: Events[ServerEvent] = Events()
        self.jobs = Jobs(self.workspace)
        self.preparations = Preparations(
            self.workspace, executor, self.events, self.jobs,
            limits.previews)
        self.preferences = PreferencesFile(self.events)
        self.renders: Renderer = renders if renders is not None \
            else RenderPool(
                functools.partial(
                    start_worker, self.workspace.root, subjects.__name__),
                self.events, self._renders_driver, limits)
        self.setup_checks = Checker[SetupCheck](
            self.workspace, 'setups', check_setup, limits.check_seconds)
        self.runs = KnownRuns(self.workspace, self.events, limits)
        self.control = RunControl(
            self.workspace, executor, self.runs, self.jobs,
            self.setup_checks, self.renders.close_models)
        self.details = Details(self.workspace, self.runs)
        self.descriptions = Descriptions(self.workspace)
        self.dataset_checks = Checker[DatasetCheck](
            self.workspace, 'datasets',
            functools.partial(check_dataset, self.workspace),
            limits.check_seconds)
        self.thumbnails = Thumbnails(self.workspace)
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
                path=folder, name=os.path.basename(folder) or folder,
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
            order=self.events.order, server=self.identity(pages),
            renders=self.renders.running(),
            preparations=self.preparations.all(),
            runs=self.runs.going_and_ended(), preferences=preferences)

    def _renders_driver(self) -> DeviceDriver | None:
        """
        Return the driver of the renders that the user prefers; None if
        they prefer none, or their preferences cannot be read.
        """
        try:
            return self.preferences.read().values.pictures
        except Invalid:
            return None

    @contextlib.asynccontextmanager
    async def running(self) -> AsyncGenerator[None]:
        """
        In the block, run what works beside the requests: what renders,
        what follows the runs, what has the previews, the jobs, and what
        releases what nothing uses. Each ends with the block, the last
        first, even if another fails to.
        """
        self._loop = asyncio.get_running_loop()
        async with contextlib.AsyncExitStack() as stack:
            for part in (
                    self.renders, self.runs, self.preparations, self.jobs,
                    Repeated(
                        self._release, self._limits.release_every_seconds,
                        "releasing what nothing uses")):
                await stack.enter_async_context(part)
            yield

    def end_answers(self) -> None:
        """
        End what is being answered and can take long: the events, which
        go on for ever, and the renders. A web server that stops waits
        for all its answers before the block of running ends.
        """
        self.events.close()
        self.renders.close()

    def _project_changed(self, change: ProjectChange) -> None:
        """
        Tell the clients that a project was written in, whichever thread
        did.
        """
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._tell_of_project, change)

    def _tell_of_project(self, change: ProjectChange) -> None:
        """Tell the clients that a project was written in."""
        self.preparations.follow(change)
        self.events.publish(
            ProjectChanged(order=self.events.count(), **dict(change)))

    async def _release(self) -> None:
        """Release what nothing uses."""
        self.evaluations.release(self._limits.unused_seconds)
        await self.renders.release(self._limits.unused_seconds)
        return_memory()
