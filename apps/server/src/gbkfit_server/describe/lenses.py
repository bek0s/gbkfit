"""
The lenses of the projects, as the library describes them: the
parameters of a lens of the options of a piece, by the names of the
lens, and its problems.
"""

import dataclasses
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel

from gbkfit.setup import describe_lens
from gbkfit_server.model import Problem
from gbkfit_server.workspace.workspace import Workspace

from .parameters import ParamInfo, param_info


__all__ = [
    'LensDescription',
    'LensInfo',
    'LensParamInfo',
    'Lenses'
]


class LensParamInfo(ParamInfo):
    """
    A parameter of a lens (see ParamInfo), with its name in its piece
    (key, e.g. theta_e of main_theta_e).
    """
    key: str


class LensInfo(BaseModel):
    """
    A lens as the library describes it (see Lenses.describe): its
    parameters, by the names of the lens (their owner, their piece:
    ['pieces', i]), and its problems.
    """
    parameters: list[LensParamInfo]
    problems: list[Problem]


@dataclasses.dataclass
class LensDescription:
    """
    A lens described: its parameters, by the names of the lens
    (e.g. sie_theta_e; see Lens.pdescs), as those of a galaxy
    (see GalaxyDescription; their owner is their piece, ['pieces', i]),
    and its problems (none but those of the lens: the values of its
    parameters are not given).
    """
    parameters: list[dict[str, Any]]
    problems: list[dict[str, Any]]


class Lenses:
    """The lenses of the projects of a workspace."""

    def __init__(self, workspace: Workspace):
        self._workspace = workspace

    def describe(
            self, project: str, lens: Mapping[str, Any]
    ) -> LensDescription:
        """
        Describe a lens of the options of a piece of a project
        (see LensDescription), as the library does (see describe_lens):
        each problem at its path; a lens with an error has no
        parameters.

        Raises
        ------
        NotFound
            If the project does not exist.
        """
        self._workspace.open_project(project)
        description = describe_lens(lens)
        problems = [
            dict(severity=p.severity, path=list(p.path), message=p.message)
            for p in description.problems]
        made = description.lens
        if made is None:
            return LensDescription([], problems)
        owners = made.param_owners()
        keys = {
            name: key for names in made.mappings()
            for key, name in names.items()}
        return LensDescription([
            param_info(name, desc, owners[name]) | dict(key=keys[name])
            for name, desc in made.pdescs().items()], problems)
