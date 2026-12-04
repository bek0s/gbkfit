"""
The steps and the references of the axes of FITS headers that GBKFIT
reads (see reference_errors): of the axes on the sky and of the spectral
axis, CDELTn (or a CD matrix), CRPIXn and CRVALn. FITS gives each a
default where it is missing (a step of 1, and 0), which GBKFIT never
takes: a missing one is an error at the name of what can be stated
instead (step, rpix and rval, and those of the spectral axis,
spectral.step, ...), unless it is stated.
"""

import re
from collections.abc import Collection

import astropy.io.fits

from gbkfit.config import InputError
from .headers import (
    CELESTIAL_PREFIXES, header_ctype, header_naxis, kept_axis)
from .spectral import header_spectral_axis


__all__ = [
    'reference_errors'
]


_CD_KEYWORDS = re.compile(r'CD\d+_\d+')


def reference_errors(
        source: str,
        header: astropy.io.fits.Header,
        shape: tuple[int, ...],
        stated: Collection[str] = ()
) -> list[InputError]:
    """
    Return the errors of the steps and the references of the axes on the
    sky and of the spectral axis of a header (of an array of the given
    shape, numpy order) that it leaves out, each at the name of what can
    be stated instead (step, rpix or rval, or those of the spectral
    axis, spectral.step, ...), unless it is stated (stated: the names of
    those stated):

    - a missing CDELTn (without a CD matrix), or with a CD matrix, a
      CDELTn too that is neither 1 nor CDn_n (FITS, and wcslib, leave it
      out; other tools read it) or no CDn_j of the axis: of the option
      step;
    - a missing CRPIXn: of rpix, and a missing CRVALn: of rval; but of
      rval and of rpix, if the other is stated alone: one reference
      stated alone takes the other from the header
      (see coords_from_header), which then needs both.

    Axes of length 1, or beyond those of the array, are not looked at:
    reading leaves them out. A step stated is that of the grid of the
    array; the header gives the direction of its axis (that of FITS
    without CDELTn).

    Parameters
    ----------
    source : str
        The file of the header, for messages.
    header : Header
        The header.
    shape : tuple of int
        The shape of the array (numpy order).
    stated : Collection of str, optional
        The names of the steps and references stated instead of those
        of the header.

    Returns
    -------
    list of InputError
        The errors.
    """
    sky = [
        axis for axis in range(header_naxis(header))
        if kept_axis(shape, axis) and header_ctype(header, axis + 1)
        .upper().startswith(CELESTIAL_PREFIXES)]
    spectral = header_spectral_axis(header, shape)
    groups = [(sky, '')]
    if spectral is not None and kept_axis(shape, spectral):
        groups.append(([spectral], 'spectral.'))
    errors = []
    for axes, prefix in groups:
        for axis in axes:
            errors += _axis_errors(source, header, axis + 1, prefix, stated)
    return errors


def _axis_errors(
        source: str,
        header: astropy.io.fits.Header,
        n: int,
        prefix: str,
        stated: Collection[str]
) -> list[InputError]:
    """
    Return the errors of the step and the references of the axis n (FITS
    order, from 1) of a header (see reference_errors), at the options of
    a prefix ('' for the sky, 'spectral.' for the spectral axis).
    """
    def error(message: str, option: str) -> InputError:
        return InputError(
            f"{source}: {message}", tuple(f'{prefix}{option}'.split('.')))

    def is_stated(option: str) -> bool:
        return f'{prefix}{option}' in stated
    errors = []
    if not is_stated('step') and (problem := _step_problem(header, n)):
        errors.append(error(problem, 'step'))
    both = is_stated('rpix') and is_stated('rval')
    for key, option, other in (
            (f'CRPIX{n}', 'rpix', 'rval'), (f'CRVAL{n}', 'rval', 'rpix')):
        if key not in header and not both:
            errors.append(error(
                f"{key} missing", other if is_stated(option) else option))
    return errors


def _step_problem(header: astropy.io.fits.Header, n: int) -> str | None:
    """
    Return the problem of the step of the axis n of a header, if any: a
    missing CDELTn (without a CD matrix), or with a CD matrix, a CDELTn
    too that is neither 1 nor CDn_n, or no CDn_j of the axis.
    """
    cd = [key for key in header if _CD_KEYWORDS.fullmatch(key)]
    cdelt = header.get(f'CDELT{n}')
    diagonal = header.get(f'CD{n}_{n}', 0.0)
    if not cd:
        return f"CDELT{n} missing" if cdelt is None else None
    if cdelt is not None and cdelt not in (1, diagonal):
        # wcslib leaves CDELTn out, as FITS says; other tools read it:
        # of 1, or of the diagonal of the matrix, they agree
        return f"CDELT{n} {cdelt:g} with CD{n}_{n} {diagonal:g}"
    if cdelt is None and not any(key.startswith(f'CD{n}_') for key in cd):
        return f"CD{n}_{n} missing"
    return None
