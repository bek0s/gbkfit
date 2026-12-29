"""
The server: what works for its clients as long as it runs, which the API
serves (see api).
"""

import contextlib
from collections.abc import AsyncGenerator
from typing import Any

from gbkfit_server.background import Repeated
from gbkfit_server.describe.fitters import Fitters
from gbkfit_server.describe.galaxies import Galaxies
from gbkfit_server.describe.lenses import Lenses
from gbkfit_server.describe.observations import Observations
from gbkfit_server.describe.setups import Setups
from gbkfit_server.errors import Invalid
from gbkfit_server.events import Events
from gbkfit_server.preferences import Preferences
from gbkfit_server.processes.memory import return_memory
from gbkfit_server.rendering.pool import Renderer, RenderPool
from gbkfit_server.runs.executor import Executor
from gbkfit_server.runs.jobs import Jobs
from gbkfit_server.runs.recipes import Recipes
from gbkfit_server.runs.watch import RunWatch
from gbkfit_server.settings import Limits
from gbkfit_server.views.datasets import Datasets
from gbkfit_server.views.instruments import Responses
from gbkfit_server.views.store import Views
from gbkfit_server.workspace.comparisons import Comparisons
from gbkfit_server.workspace.workspace import Workspace


__all__ = [
    'Server'
]


class Server:
    """
    What works for the clients of a folder: its workspace, and what
    describes, draws, renders, runs and follows what is in it.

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
    limits : Limits, optional
        How much it uses.

    Attributes
    ----------
    workspace : Workspace
    events : Events
    jobs : Jobs
    runs : RunWatch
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
            renders: Renderer | None = None,
            limits: Limits = Limits()
    ):
        self._limits = limits
        self.workspace = Workspace(root)
        self.events = Events()
        self.jobs = Jobs(self.workspace, executor, self.events)
        self.runs = RunWatch(self.workspace, self.jobs, self.events)
        self.views = Views(self.workspace, limits.cube_bytes)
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
                self.workspace, self.events, self._pictures_driver,
                limits.renders, limits.quick)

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

    @contextlib.asynccontextmanager
    async def running(self) -> AsyncGenerator[None]:
        """
        In the block, run what works beside the requests: what renders,
        the jobs, what follows the runs, and what releases what nothing
        uses. Each ends with the block, the last first, even if another
        fails to.
        """
        async with contextlib.AsyncExitStack() as stack:
            for part in (self.renders, self.runs, self.jobs, Repeated(
                    self._release, self._limits.look,
                    "releasing what nothing uses")):
                await stack.enter_async_context(part)
            yield

    async def _release(self) -> None:
        """Release what nothing uses."""
        self.views.release(self._limits.unused)
        await self.renders.release(self._limits.unused)
        return_memory()
