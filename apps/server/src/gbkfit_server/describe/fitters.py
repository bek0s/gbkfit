"""
The problems of the options of a fitter of a project.
"""

from collections.abc import Mapping
from typing import Any

from gbkfit.config import collect_problems, paths_relative_to, strict_mode
from gbkfit.fitting import fitter_parser
from gbkfit_server.model import Problem
from gbkfit_server.workspace.workspace import Workspace

from .problems import problem_of


__all__ = [
    'Fitters'
]


class Fitters:
    """
    The fitters of the projects of a workspace: what is wrong with them.

    Parameters
    ----------
    workspace : Workspace
        The workspace of the projects.
    """

    def __init__(self, workspace: Workspace):
        self._workspace = workspace

    def describe(
            self, project: str, fitter: Mapping[str, Any]
    ) -> list[Problem]:
        """
        Return the problems of a fitter of the options of a piece of a
        project (its files relative to the project), each at the path of
        its option.

        Raises
        ------
        NotFound
            If the project does not exist.
        """
        root = self._workspace.open_project(project).path
        with strict_mode(False), collect_problems() as problems, \
                paths_relative_to(root):
            fitter_parser.load(dict(fitter))
        return [problem_of(p) for p in problems]
