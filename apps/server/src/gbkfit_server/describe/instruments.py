"""
The descriptions of the PSFs and the LSFs of a project, and of those of
its observations.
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
    """The width and the problems of a PSF."""
    width: PSFWidth | None
    """
    null if the PSF is a point, has an error, or has a `width_problem`.
    """
    width_problem: str | None
    """Why the width cannot be measured; null if it can."""


class WidthUnit(Model):
    """A unit in which the options of an LSF give a width."""
    unit: str
    kind: str | None
    """
    The kind of quantity of the unit, e.g. 'wavelength'; null for
    channels.
    """


class LSFDescription(Problems):
    """The units, the width and the problems of an LSF."""
    units: tuple[WidthUnit, ...] | None
    """The units of the widths; null if the LSF has an error."""
    fwhm: Quantity | None
    """
    The full width at half maximum, on an axis of velocities. null if
    the LSF is a point, has several peaks, has an error, or has a
    `fwhm_problem`.
    """
    fwhm_problem: str | None
    """
    Why the width cannot be measured, e.g. because the rest of a line is
    missing; null if it can.
    """


def describe_psf(workspace: Workspace, draft: Draft) -> PSFDescription:
    """Describe a PSF."""
    project, options = draft_options(workspace, draft, 'psfs')
    return psf_description(options, project.path)


def describe_lsf(workspace: Workspace, draft: Draft) -> LSFDescription:
    """
    Describe an LSF alone, without the channels of an observation and
    without the rest of a line.
    """
    project, options = draft_options(workspace, draft, 'lsfs')
    return lsf_description(options, project.path, LSFChannels())


def psf_description(options: Options, folder: str) -> PSFDescription:
    """
    Describe a PSF.

    Parameters
    ----------
    options : dict
        The options of the PSF.
    folder : str
        The folder that the paths in the options are relative to.
    """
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
    Describe an LSF.

    Parameters
    ----------
    options : dict
        The options of the LSF.
    folder : str
        The folder that the paths in the options are relative to.
    channels : LSFChannels
        The channels of the data and the rest of the line, on which the
        width of the LSF can depend.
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
