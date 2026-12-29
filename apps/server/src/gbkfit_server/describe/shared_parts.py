"""
The parts that observations share by name (a PSF, an LSF or a noise):
their problems.
"""

import dataclasses
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel

import gbkfit.units
from gbkfit.config import collect_problems, paths_relative_to, strict_mode
from gbkfit.instrument import WIDTH_KINDS, lsf_parser, psf_parser
from gbkfit.observation import noise_parser
from gbkfit_server.model import Problem
from gbkfit_server.workspace.workspace import Workspace

from .problems import option_problem


__all__ = [
    'PartDescription',
    'PartInfo',
    'WidthInfo',
    'describe_part'
]


class WidthInfo(BaseModel):
    """
    A unit of the widths of an LSF, and its kind (see the library's
    WIDTH_KINDS; e.g. Angstrom, of wavelength).
    """
    unit: str
    kind: str | None


class PartInfo(BaseModel):
    """
    A part that observations share as the library describes it (see
    Observations.describe_part): its problems, and of an LSF with no
    error, the units of its widths, which tell what it needs to be drawn
    (e.g. Angstrom, of wavelength: a rest of a line).
    """
    problems: list[Problem]
    widths: list[WidthInfo] | None


@dataclasses.dataclass
class PartDescription:
    """
    A part that observations share (a PSF, an LSF or a noise) as the
    library describes it: its problems, each at the path of its option,
    and of an LSF with no error, the units of its widths, each with its
    kind (see LSF.width_units and WIDTH_KINDS), which tell what it needs
    to be drawn (e.g. Angstrom, of wavelength: a rest of a line).
    """
    problems: list[dict[str, Any]]
    widths: list[dict[str, str | None]] | None


# The parsers of the parts that observations share, by family
_PARTS = dict(psf=psf_parser, lsf=lsf_parser, noise=noise_parser)


def describe_part(
        workspace: Workspace,
        project: str,
        family: Literal['psf', 'lsf', 'noise'],
        part: Mapping[str, Any]
) -> PartDescription:
    """
    Describe a part that observations share (a PSF, an LSF or a
    noise) of the options of a piece of a project (its files
    relative to the project; see PartDescription).

    Raises
    ------
    NotFound
        If the project does not exist.
    """
    root = workspace.open_project(project).path
    with strict_mode(False), collect_problems() as problems, \
            paths_relative_to(root):
        made = _PARTS[family].load(dict(part))
    widths = None
    if family == 'lsf' and not any(
            problem.severity == 'error' for problem in problems):
        widths = [
            dict(unit=gbkfit.units.format_unit(unit),
                 kind=WIDTH_KINDS.kind_of(unit))
            for unit in sorted(made.width_units(), key=str)]
    return PartDescription(
        [option_problem(problem) for problem in problems], widths)
