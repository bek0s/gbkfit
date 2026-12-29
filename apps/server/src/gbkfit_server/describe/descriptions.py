"""
What the library says of the pieces and the setups of the projects of a
workspace, saved or as they are edited (see Descriptions).
"""

from gbkfit.config import TypedParser
from gbkfit.fitting import fitter_parser
from gbkfit_server.model import Problems
from gbkfit_server.workspace.drafts import Draft
from gbkfit_server.workspace.workspace import Workspace

from .problems import loaded


__all__ = [
    'Descriptions'
]


class Descriptions:
    """
    What the library says of the pieces and the setups of the projects
    of a workspace. Each raises NotFound if there is no such project.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    """

    def __init__(self, workspace: Workspace):
        self._workspace = workspace

    def fitter(self, draft: Draft) -> Problems:
        """Return the problems of a fitter."""
        return self._problems(fitter_parser, draft)

    def _folder(self, draft: Draft) -> str:
        """Return the folder of the project of a piece."""
        return self._workspace.open_project(draft.project).path

    def _problems(self, parser: TypedParser, draft: Draft) -> Problems:
        """Return the problems of a piece that a parser makes."""
        problems, _ = loaded(parser, draft.content, self._folder(draft))
        return Problems(problems=problems)
