"""
The server (see Server). It has all the objects that work for the
clients, and the API gives access to them (see api).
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
from gbkfit_server.rendering.pool import (
    Render,
    RenderChanged,
    Renderer,
    RenderPool,
)
from gbkfit_server.rendering.worker import start_worker
from gbkfit_server.runs.control import RunControl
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
from gbkfit_server.views.thumbnails import Thumbnails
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
    """The absolute path of the folder."""
    name: str
    is_project: bool
    """
    Whether the folder itself is a project. It is then the only project,
    with the path '.'.
    """


class ServerIdentity(Model):
    """The identity of the server, and the folder that it serves."""
    name: str
    version: str
    instance: str
    """An id that is new each time the server starts."""
    workspace: WorkspaceFolder
    pages: tuple[str, ...]
    """The names of the pages. Each page is served at /<name>/."""


class Snapshot(Model):
    """
    The first event of a connection. It has the present state of all
    that the later events change.
    """
    type: Literal['snapshot'] = 'snapshot'
    order: int
    """All later events have a higher order."""
    server: ServerIdentity
    renders: tuple[Render, ...]
    """The renders that are going on, except quick ones."""
    preparations: tuple[Preparation, ...]
    runs: tuple[Run, ...]
    """
    The runs that wait or run. They are the runs of this server, and of
    the projects whose runs were asked for. The last 8 runs that ended
    since the server started are also here, so that a page that is
    opened later can list them.
    """
    preferences: Preferences | None
    """
    null if the file of the preferences cannot be read. `/preferences`
    then says why.
    """


type ServerEvent = Annotated[
    Snapshot | RenderChanged | PreparationChanged | RunChanged | RunDeleted
    | ProgressChanged | ProjectChanged | PreferencesChanged,
    Field(discriminator='type')]


class Server:
    """
    The server of a folder. It makes the objects below, and connects
    them.

    Parameters
    ----------
    root : str
        The folder (see Workspace).
    executor : Executor
        The executor that runs the fits and the preparations.
    renders : Renderer, optional
        The object that does the renders. The default is a pool of
        workers (see RenderPool) that use the device from the
        preferences of the user.
    limits : ServerLimits, optional
        The limits of the server.

    Attributes
    ----------
    workspace : Workspace
        The projects and their files.
    overviews : Overviews
        The overviews of the projects.
    events : Events
        The events for the clients.
    jobs : Jobs
        The work that is going on in the projects.
    preparations : Preparations
        The preparations of files of data.
    runs : KnownRuns
        The runs that the server follows.
    control : RunControl
        The object that starts, stops, resumes and deletes runs.
    setup_checks : Checker
        The checks of the setups.
    dataset_checks : Checker
        The checks of the datasets.
    thumbnails : Thumbnails
        The small pictures of the datasets.
    renders : Renderer
        The object that does the renders.
    evaluations : Evaluations
        The evaluations of the models, and the views of data.
    preferences : PreferencesFile
        The preferences of the user.
    """

    def __init__(
            self, root: str, executor: Executor,
            renders: Renderer | None = None,
            limits: ServerLimits = ServerLimits()
    ):
        self._limits = limits
        self._instance = uuid.uuid4().hex
        # The event loop of the requests; None before the server runs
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
        self.dataset_checks = Checker[DatasetCheck](
            self.workspace, 'datasets',
            functools.partial(check_dataset, self.workspace),
            limits.check_seconds)
        self.thumbnails = Thumbnails(self.workspace)
        self.evaluations = Evaluations(
            self.workspace, self.renders, limits.cube_bytes)

    def identity(self, pages: Iterable[str]) -> ServerIdentity:
        """
        Return the identity of the server.

        Parameters
        ----------
        pages : iterable of str
            The names of the pages that are served.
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
        Return the present state for a client that connects (see
        identity for pages).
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
        Return the driver of the renders from the preferences. Return
        None if it is not set, or if the preferences cannot be read.
        """
        try:
            return self.preferences.read().values.pictures
        except Invalid:
            return None

    @contextlib.asynccontextmanager
    async def running(self) -> AsyncGenerator[None]:
        """
        Run the parts of the server that work in the background, while
        the block of this context manager runs. At the end of the block,
        the parts end in the reverse order, even if one of them fails.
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
        End the answers that can take long: the events, which never end
        on their own, and the renders. A web server that stops first
        waits for all answers, and only then ends the block of running.
        """
        self.events.close()
        self.renders.close()

    def _project_changed(self, change: ProjectChange) -> None:
        """
        Handle a change of a project. The change can come from any
        thread.
        """
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._tell_of_project, change)

    def _tell_of_project(self, change: ProjectChange) -> None:
        """Handle a change of a project, in the event loop."""
        self.preparations.follow(change)
        self.events.publish(
            ProjectChanged(order=self.events.count(), **dict(change)))

    async def _release(self) -> None:
        """Free the memory that was not used for a while."""
        self.evaluations.release(self._limits.unused_seconds)
        await self.renders.release(self._limits.unused_seconds)
        return_memory()
