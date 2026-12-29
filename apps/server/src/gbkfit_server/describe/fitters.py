"""
The fitters of the library: what each kind of fitter is and gives, and
what the free elements of its fits take (see the library's FitterInfo
and FitParam.properties), and the problems of the options of a fitter of
a project.
"""

import dataclasses
from collections.abc import Mapping
from typing import Any, Literal, cast

from pydantic import BaseModel

from gbkfit.config import (
    collect_problems,
    paths_relative_to,
    registered_families,
    strict_mode,
)
from gbkfit.fitting import FITTER_FAMILY_TITLES, Fitter, fitter_parser
from gbkfit_server.workspace.workspace import Workspace


__all__ = [
    'FitterKind',
    'FitterKindInfo',
    'Fitters'
]


class FitterKindInfo(BaseModel):
    """
    A kind of fitter of the library (see the service's FitterKind): its
    type, what it is (its family, and its title), what it gives besides
    its solutions and their uncertainty, what it needs of the objective,
    whether it evaluates points in batches, the fewest free elements it
    fits, and the properties of the free elements it reads (null: those
    of the fitter it runs).
    """
    type: str
    family: Literal[
        'least_squares', 'optimizer', 'mcmc', 'nested', 'grid',
        'multistart']
    family_title: str
    gives: list[Literal['posterior', 'evidence']]
    needs: list[Literal['residuals']]
    batches: bool
    min_free: int
    properties: list[str] | None


@dataclasses.dataclass
class FitterKind:
    """
    A kind of fitter of the library (see FitterInfo): its type, what it
    is (its family: least squares, an optimizer, a grid, multi-start,
    MCMC or nested sampling) and the title of that, what it gives
    besides its solutions and their uncertainty (a posterior, an
    evidence), what it needs of the objective (its residuals), whether
    it evaluates points in batches, the fewest free elements it fits,
    and the properties of the free elements that it reads (e.g. a prior;
    None: those of another fitter that it runs, as multi-start runs an
    optimizer).
    """
    type: str
    family: str
    family_title: str
    gives: list[str]
    needs: list[str]
    batches: bool
    min_free: int
    properties: list[str] | None


class Fitters:
    """
    The fitters of the library, and the problems of the fitters of the
    projects of a workspace.

    Parameters
    ----------
    workspace : Workspace
        The workspace of the projects.
    """

    def __init__(self, workspace: Workspace):
        self._workspace = workspace

    @staticmethod
    def kinds() -> list[FitterKind]:
        """
        Return the kinds of fitters of the library, by family (in the
        order of FITTER_FAMILY_TITLES), each family in the order of its
        types.
        """
        kinds = [
            _kind(member.type, cast(type[Fitter], member.cls))
            for member in registered_families()['fitter'].members]
        order = list(FITTER_FAMILY_TITLES)
        return sorted(kinds, key=lambda kind: order.index(kind.family))

    def describe(
            self, project: str, fitter: Mapping[str, Any]
    ) -> list[dict[str, Any]]:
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
        return [
            dict(severity=p.severity, path=list(p.path), message=p.message)
            for p in problems]


def _kind(type_: str, cls: type[Fitter]) -> FitterKind:
    """
    Return the kind of fitter of a class of fitters (see FitterKind).
    """
    info = cls.info
    # The class of the options of the free elements, of its kind; none
    # of a fitter that runs another, whose fits take those of the other
    params = info.fit_param_class
    return FitterKind(
        type=type_, family=info.family,
        family_title=FITTER_FAMILY_TITLES[info.family],
        gives=list(info.gives),
        needs=list(info.needs), batches=info.batches,
        min_free=info.min_free,
        properties=None if params is None else list(params.properties))
