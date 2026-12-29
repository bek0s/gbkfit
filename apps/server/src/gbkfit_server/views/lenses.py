"""
What a lens makes of a source behind it, to look at it: its deflection
over a field of its plane, its critical curves and its caustics.
"""

import math
from collections.abc import Callable, Sequence

import numpy as np
from pydantic import Field

from gbkfit.config import paths_relative_to
from gbkfit.cosmology import DEFAULT
from gbkfit.driver import DriverHost
from gbkfit.lensing import (
    Deflects,
    Lens,
    LensEPL,
    LensNFW,
    LensSIE,
    OfGalaxy,
    SkyPoints,
    critical_curves,
    quoted_factor,
)
from gbkfit.params import ModelEvaluationError
from gbkfit_server.arrays import Arrays
from gbkfit_server.errors import input_errors
from gbkfit_server.model import Options, Point
from gbkfit_server.scene.param_values import param_values
from gbkfit_server.workspace.drafts import Draft
from gbkfit_server.workspace.named_pieces import given_values, piece_options
from gbkfit_server.workspace.workspace import Workspace


__all__ = [
    'LensRequest',
    'LensView',
    'view_lens'
]


# The field a view of a lens is fitted to (see _fitted_half): its
# half-width, of a lens of no Einstein radius (arcsec), and of one with,
# in Einstein radii; and the round fields (their width, arcsec, times a
# power of ten; the Studio zooms by them too)
_FIELD = 2.0
_FIELD_IN_EINSTEIN_RADII = 2.5
_ROUND_FIELDS = (1, 1.5, 2, 3, 4, 6, 8)

# The rays the Einstein radius of a lens is found along
# (see _einstein_radius): their number, and the distances along them
# (arcsec)
_RAYS = 16
_RADII = np.geomspace(1e-3, 1e3, 241)

# The pieces placed by a centre (see the module of the pieces)
_CENTRED = (LensSIE, LensEPL, LensNFW)


class LensRequest(Draft):
    """A lens to view."""
    values: Options = {}
    """
    Those of its parameters. The others have those that it is saved
    with, if it is asked for by its name, or else their defaults.
    """
    size: int = Field(96, ge=16, le=256)
    """The points across the field."""
    half_width: float | None = Field(None, gt=0)
    """Half the width of the field, arcsec; null: fitted to the lens."""
    centre: Point | None = None
    """That of the field, arcsec; null: fitted to the lens."""
    hidden: tuple[int, ...] = ()
    """The pieces that bend nothing in the view, by index."""


class LensView(Arrays):
    """
    What a lens makes of a source behind it: the arrays 'alpha_x' and
    'alpha_y', its deflection at the points of the field (arcsec;
    ny, nx; y up).
    """
    half_width: float
    """arcsec"""
    centre: Point
    """arcsec"""
    source_redshift: float | None
    """
    That of the source it is of: that of the lens, or else of its first
    quoted piece; null: a source at D_ls / D_s = 1.
    """
    critical: tuple[tuple[Point, ...], ...]
    """The lines of its critical curves, arcsec."""
    caustics: tuple[tuple[Point, ...], ...]
    """Those of its caustics and its cuts, arcsec."""
    left_out: tuple[str, ...]
    """
    The pieces that the view leaves out: the masses of galaxies, which
    the setups of these lay out.
    """


def view_lens(
        workspace: Workspace, request: LensRequest
) -> tuple[LensView, dict[str, np.ndarray]]:
    """
    Return what a lens makes of a source behind it, and its deflection.
    Without the pieces hidden, it is still the whole of it: e.g. the
    source of the view is that of all its pieces.

    Raises
    ------
    NotFound
        If the project or the lens does not exist.
    Invalid
        If the lens or its values are not valid.
    """
    project = workspace.open_project(request.project)
    options = piece_options(project, 'lenses', request.content)
    given = given_values(project, request.content, request.values)
    hidden = request.hidden
    with input_errors():
        with paths_relative_to(project.path):
            made = Lens.load(dict(options))
        values = param_values(made, given.properties)
    values = {
        name: float(np.ravel(values[name])[0]) for name in made.pdescs()}
    # A piece hidden deflects nothing
    factors = [
        0.0 if i in hidden else factor for i, factor in enumerate(
            made.quoted_factors(made.redshift(), DEFAULT))]
    shown = [
        piece for i, piece in enumerate(made.pieces()) if i not in hidden]
    centres = [
        (values[f'{piece.name()}_xpos'], values[f'{piece.name()}_ypos'])
        for piece in shown if isinstance(piece, _CENTRED)]
    source = _view_source(made)
    view = 1.0 if source is None \
        else quoted_factor(made.redshift(), source, DEFAULT)
    driver = DriverHost()
    # The masses of galaxies, which their setups lay out, are left
    # out: they bend nothing here
    galaxies = {
        piece.galaxy(): _NoBending() for piece in made.pieces()
        if isinstance(piece, OfGalaxy)}

    def deflection(
            x: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        # At the source of the view: alpha-hat D_ls / D_s
        ax, ay = made.deflection(
            SkyPoints(x, y, (0.0, 0.0)), values, factors, driver,
            galaxies)
        return np.asarray(ax) / view, np.asarray(ay) / view

    centre = request.centre or _fitted_centre(centres)
    half = request.half_width or _fitted_half(centres, centre, deflection)
    axis_x = np.linspace(centre[0] - half, centre[0] + half, request.size)
    axis_y = np.linspace(centre[1] - half, centre[1] + half, request.size)
    x, y = np.meshgrid(axis_x, axis_y)
    # E.g. deflection maps that do not cover the field are a mistake
    with input_errors():
        ax, ay = deflection(x.ravel(), y.ravel())
    ax, ay = ax.reshape(x.shape), ay.reshape(x.shape)

    def mapping(
            x: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        # The lens equation: beta = theta - alpha
        ax, ay = deflection(x, y)
        return x - ax, y - ay

    curves = critical_curves(
        axis_x, axis_y, mapping, (x - ax, y - ay), centres)
    return LensView(
        half_width=float(half), centre=(float(centre[0]), float(centre[1])),
        source_redshift=source,
        critical=tuple(map(_points, curves.critical)),
        caustics=tuple(map(_points, (*curves.caustics, *curves.cuts))),
        left_out=tuple(
            piece.name() for piece in shown
            if not isinstance(piece, Deflects))
    ), dict(alpha_x=ax, alpha_y=ay)


class _NoBending:
    """
    The bending of the light by a galaxy left out of a view of a lens
    (whose piece is its mass; see GalaxyBending): none.
    """

    def deflection(
            self, points: SkyPoints
    ) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(np.shape(points.x)), np.zeros(np.shape(points.y))


def _fitted_centre(
        centres: Sequence[Point]
) -> Point:
    """
    Return the centre of the field a view of a lens is fitted to: the
    middle of the centres of its pieces (those placed by one), (0, 0) if
    none has one (as a shear and a sheet).
    """
    if not centres:
        return 0.0, 0.0
    xs, ys = zip(*centres, strict=True)
    return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2


def _fitted_half(
        centres: Sequence[Point],
        centre: Point,
        deflection: Callable[
            [np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
) -> float:
    """
    Return the half-width of the field a view of a lens about a centre
    is fitted to: a round field (see _ROUND_FIELDS) that holds its
    Einstein radius times _FIELD_IN_EINSTEIN_RADII (or _FIELD, without
    one) and the centres of its pieces (see _fitted_centre), and that
    its deflection covers.
    """
    radius, reach = _einstein_radius(centre, deflection)
    half = _FIELD if radius is None else _FIELD_IN_EINSTEIN_RADII * radius
    for x, y in centres:
        half = max(half, 1.25 * math.hypot(x - centre[0], y - centre[1]))
    # The field, whose corners are within the reach of the deflection
    largest = 2 * reach / math.sqrt(2)
    field = _round_field(2 * half, up=True)
    if field > largest:
        field = _round_field(largest, up=False)
    return field / 2


def _einstein_radius(
        centre: Point,
        deflection: Callable[
            [np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
) -> tuple[float | None, float]:
    """
    Return the Einstein radius of a lens about a centre, the largest
    along the rays from it (where its deflection outwards falls short of
    the distance, as at the ring of a round lens), None if it has none
    (e.g. a shear, a sheet), and the reach of its deflection: the
    distance it is known within (deflection maps cover a part of the
    sky).
    """
    angles = np.linspace(0, 2 * np.pi, _RAYS, endpoint=False)[:, None]
    radii = _RADII
    while True:
        x = centre[0] + radii * np.cos(angles)
        y = centre[1] + radii * np.sin(angles)
        try:
            ax, ay = deflection(x.ravel(), y.ravel())
            break
        except ModelEvaluationError:
            # Closer, by halves
            radii = radii[radii <= radii[-1] / 2]
            if len(radii) < 2:
                return None, float(_RADII[0])
    outwards = (ax.reshape(x.shape) * np.cos(angles)
                + ay.reshape(y.shape) * np.sin(angles))
    # Along each ray, the distance past the last that the deflection
    # reaches beyond, of the rays it falls short of in the end
    reaches = outwards > radii
    found = [
        radii[min(np.flatnonzero(ray)[-1] + 1, len(radii) - 1)]
        for ray in reaches if ray.any() and not ray[-1]]
    return (float(max(found)) if found else None), float(radii[-1])


def _round_field(field: float, up: bool) -> float:
    """
    Return the round field (see _ROUND_FIELDS) nearest a field, of those
    not smaller (up) or not larger.
    """
    power = 10.0 ** math.floor(math.log10(field))
    rounds = [r * power for r in (*_ROUND_FIELDS, 10)]
    if up:
        return next(r for r in rounds if r >= field * (1 - 1e-9))
    return max(r for r in rounds if r <= field * (1 + 1e-9))


def _points(line: np.ndarray) -> tuple[Point, ...]:
    """Return the points of a line, rounded."""
    return tuple(
        (round(x, 5), round(y, 5)) for x, y in line.tolist())


def _view_source(lens: Lens) -> float | None:
    """
    Return the redshift of the source a view of a lens is of: its own
    source_redshift, or else that of its first quoted piece; None
    without quoted pieces (a view at D_ls / D_s = 1). Each piece is
    scaled to it from its own source.
    """
    if (source := lens.source_redshift()) is not None:
        return source
    return next((
        source for piece in lens.pieces()
        if (source := lens.source_redshift_of(piece)) is not None), None)
