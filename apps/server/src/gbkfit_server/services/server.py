"""
The server: its services, which the API serves (see gbkfit_server.api).
"""

import asyncio
import contextlib
from typing import Any

from .background import repeat
from .checks import Checks
from .comparisons import Comparisons
from .datasets import Datasets
from .errors import Invalid
from .events import Events
from .executors import Executor
from .fitters import Fitters
from .galaxies import Galaxies
from .jobs import Jobs
from .lenses import Lenses
from .memory import return_memory
from .observations import Observations
from .preferences import Preferences
from .recipes import Recipes
from .render_pool import Renderer, RenderPool
from .responses import Responses
from .run_watch import RunWatch
from .sessions import Sessions
from .setups import Setups
from .views import Views
from .workspace import Workspace


__all__ = [
    'Server'
]


# How long what nothing uses is kept (the cubes in memory, the processes
# of the renders and those of the sessions, with what they hold of the
# GPU), and how often it is looked for (s)
_UNUSED = 600
_LOOK = 60


class Server:
    """
    The services of a server of a folder.

    Parameters
    ----------
    root : str
        The folder (see Workspace).
    executor : Executor
        What runs the jobs.
    preferences : Preferences, optional
        The preferences of the user; by default those in their folder
        (see Preferences).
    renders : Renderer, optional
        What renders; by default a pool of workers (see RenderPool), on
        the device that the user prefers.

    Attributes
    ----------
    workspace : Workspace
    events : Events
    jobs : Jobs
    runs : RunWatch
    sessions : Sessions
    checks : Checks
    views : Views
    responses : Responses
    fitters : Fitters
    datasets : Datasets
    comparisons : Comparisons
    galaxies : Galaxies
    lenses : Lenses
    observations : Observations
    setups : Setups
    recipes : Recipes
    renders : Renderer
    preferences : Preferences
    """

    def __init__(
            self, root: str, executor: Executor,
            preferences: Preferences | None = None,
            renders: Renderer | None = None
    ):
        self.workspace = Workspace(root)
        self.events = Events()
        self.jobs = Jobs(self.workspace, executor, self.events)
        self.runs = RunWatch(self.workspace, self.jobs, self.events)
        self.sessions = Sessions(self.workspace)
        self.checks = Checks(self.workspace)
        self.views = Views(self.workspace)
        self.responses = Responses(self.workspace)
        self.fitters = Fitters(self.workspace)
        self.datasets = Datasets(self.workspace)
        self.comparisons = Comparisons(self.workspace)
        self.galaxies = Galaxies(self.workspace)
        self.lenses = Lenses(self.workspace)
        self.observations = Observations(self.workspace)
        self.setups = Setups(self.workspace)
        self.recipes = Recipes(self.workspace)
        self.preferences = preferences if preferences is not None \
            else Preferences()
        self.renders: Renderer = renders if renders is not None \
            else RenderPool(
                self.workspace, self.events, self._pictures_driver)
        self._releasing: asyncio.Task[None] | None = None

    def _pictures_driver(self) -> dict[str, Any] | None:
        """
        Return the driver of the renders that the user prefers (the
        preference 'pictures', e.g. {type: cuda, device: 1}); None if
        they prefer none, or their preferences cannot be read.
        """
        try:
            driver = self.preferences.read().get('pictures')
        except Invalid:
            return None
        known = isinstance(driver, dict) and driver.get('type') in (
            'host', 'cuda')
        return driver if known else None

    def start(self) -> None:
        """
        Remove what a server that did not close left (see
        Jobs.clear_previews), and start to follow the runs, and to
        release what nothing uses.
        """
        self.jobs.clear_previews()
        self.runs.start()
        self._releasing = asyncio.create_task(
            repeat(self._release, _LOOK, "releasing what nothing uses"))

    async def close(self) -> None:
        """Close the sessions, stop the jobs, and end the renders."""
        if self._releasing is not None:
            self._releasing.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._releasing
        await self.sessions.close_all()
        await self.jobs.close()
        await self.runs.close()
        await self.renders.close()

    async def _release(self) -> None:
        """Release what nothing uses."""
        self.views.release(_UNUSED)
        await self.renders.release(_UNUSED)
        await self.sessions.release(_UNUSED)
        return_memory()
