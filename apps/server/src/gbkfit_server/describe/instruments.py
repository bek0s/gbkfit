"""
What the library says of the PSFs and the LSFs of a project, and of
those of its observations.
"""

import gbkfit.units
from gbkfit.instrument import WIDTH_KINDS, lsf_parser, psf_parser
from gbkfit_server.errors import Invalid
from gbkfit_server.model import Model, Options, Problems, Quantity
from gbkfit_server.scene.axes import KMS, PSFWidth
from gbkfit_server.scene.responses import LSFChannels, draw_lsf, psf_width
from gbkfit_server.workspace.drafts import Draft
from gbkfit_server.workspace.named_pieces import draft_options
from gbkfit_server.workspace.workspace import Workspace

from .problems import loaded


__all__ = [
    'LSFDescription',
    'PSFDescription',
    'WidthUnit',
    'describe_lsf',
    'describe_psf',
    'lsf_description',
    'psf_description'
]


class PSFDescription(Problems):
    """What the library says of a PSF."""
    width: PSFWidth | None
    """null: it is a point, or it has an error or a width_problem."""
    width_problem: str | None
    """Why its width cannot be measured."""


class WidthUnit(Model):
    """A unit that widths of an LSF are given in."""
    unit: str
    kind: str | None
    """What it is of (e.g. 'wavelength'); null: of channels."""


class LSFDescription(Problems):
    """What the library says of an LSF."""
    units: tuple[WidthUnit, ...] | None
    """Those of its widths; null: it has an error."""
    fwhm: Quantity | None
    """
    Its full width at half maximum on an axis of velocities; null: it is
    a point or has several peaks, or it has an error or a fwhm_problem.
    """
    fwhm_problem: str | None
    """
    Why it cannot be measured (e.g. it needs the rest of a line).
    """


def describe_psf(workspace: Workspace, draft: Draft) -> PSFDescription:
    """Describe a PSF."""
    project, options = draft_options(workspace, draft, 'psfs')
    return psf_description(options, project.path)


def describe_lsf(workspace: Workspace, draft: Draft) -> LSFDescription:
    """Describe an LSF, on channels of no line and no data."""
    project, options = draft_options(workspace, draft, 'lsfs')
    return lsf_description(options, project.path, LSFChannels())


def psf_description(options: Options, folder: str) -> PSFDescription:
    """Describe a PSF of options, its files relative to a folder."""
    problems, psf = loaded(psf_parser, options, folder)
    width, why = None, None
    if psf is not None:
        try:
            width = psf_width(psf)
        except Invalid as e:
            why = str(e)
    return PSFDescription(problems=problems, width=width, width_problem=why)


def lsf_description(
        options: Options, folder: str, channels: LSFChannels
) -> LSFDescription:
    """
    Describe an LSF of options, its files relative to a folder, with its
    width at the rest and for the data of these channels.
    """
    problems, lsf = loaded(lsf_parser, options, folder)
    if lsf is None:
        return LSFDescription(
            problems=problems, units=None, fwhm=None, fwhm_problem=None)
    fwhm, why = None, None
    try:
        width = draw_lsf(lsf, channels).fwhm
        fwhm = None if width is None else Quantity(value=width, unit=KMS)
    except Invalid as e:
        why = str(e)
    return LSFDescription(
        problems=problems,
        units=tuple(
            WidthUnit(
                unit=gbkfit.units.format_unit(unit),
                kind=WIDTH_KINDS.kind_of(unit))
            for unit in sorted(lsf.width_units(), key=str)),
        fwhm=fwhm, fwhm_problem=why)
