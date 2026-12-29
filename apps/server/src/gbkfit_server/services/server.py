"""
The server: its services, which the API serves (see gbkfit_server.api).
"""

from typing import Any

from .checks import Checks
from .errors import Invalid
from .events import Events
from .comparisons import Comparisons
from .datasets import Datasets
from .fitters import Fitters
from .galaxies import Galaxies
from .lenses import Lenses
from .observations import Observations
from .recipes import Recipes
from .setups import Setups
from .executors import Executor
from .jobs import Jobs
from .preferences import Preferences
from .render_pool import RenderPool
from .responses import Responses
from .run_watch import RunWatch
from .sessions import Sessions
from .views import Views
from .workspace import Workspace


__all__ = [
    'Server'
]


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
    renders : RenderPool
    preferences : Preferences
    """

    def __init__(
            self, root: str, executor: Executor,
            preferences: Preferences | None = None):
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
        self.renders = RenderPool(
            self.workspace, self.events, self._pictures_driver)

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
        Jobs.clear_previews), and start to follow the runs.
        """
        self.jobs.clear_previews()
        self.runs.start()

    async def close(self) -> None:
        """Close the sessions, stop the jobs, and end the renders."""
        await self.sessions.close_all()
        await self.jobs.close()
        await self.runs.close()
        await self.renders.close()
