"""
The picture of a lens: its deflection over a field on the sky, its
critical curves and its caustics.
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
from gbkfit_server.workspace.named_pieces import draft_options, given_values
from gbkfit_server.workspace.workspace import Workspace


__all__ = [
    'LensRequest',
    'LensView',
    'view_lens'
]


# For the size of the field that suits a lens (see _fitted_half). _FIELD
# is the half-width for a lens without an Einstein radius, in arcsec.
# For other lenses the half-width is given in Einstein radii. The width
# is then rounded to one of _ROUND_FIELDS times a power of ten, in
# arcsec. The zoom of the page has the same widths.
_FIELD = 2.0
_FIELD_IN_EINSTEIN_RADII = 2.5
_ROUND_FIELDS = (1, 1.5, 2, 3, 4, 6, 8)

# For the search for the Einstein radius along rays from the centre of a
# lens (see _einstein_radius): the number of rays, and the distances of
# the points on each ray, in arcsec
_RAYS = 16
_RADII = np.geomspace(1e-3, 1e3, 241)

# The pieces of a lens that have a centre (see gbkfit.lensing.pieces)
_CENTRED = (LensSIE, LensEPL, LensNFW)


class LensRequest(Draft):
    """A lens to draw."""
    values: Options = {}
    """
    The values of the parameters. For a saved lens, parameters without a
    value here have their saved value, or else their default.
    """
    size: int = Field(96, ge=16, le=256)
    """The number of points along each side of the field."""
    half_width: float | None = Field(None, gt=0)
    """
    Half of the width of the field, in arcsec; null for a field that
    suits the lens.
    """
    centre: Point | None = None
    """
    The centre of the field, in arcsec; null for the middle of the
    pieces of the lens.
    """
    hidden: tuple[int, ...] = ()
    """
    The indices of the pieces of the lens that are hidden. They deflect
    nothing in the picture.
    """


class LensView(Arrays):
    """
    The picture of a lens. The arrays `alpha_x` and `alpha_y` have the
    deflection at the points of the field, in arcsec. Their shape is
    (ny, nx), with y upwards.
    """
    half_width: float
    """Half of the width of the field, in arcsec."""
    centre: Point
    """The centre of the field, in arcsec."""
    source_redshift: float | None
    """
    The redshift of the source for which the lens is drawn. It is the
    source redshift of the lens, or else that of its first quoted piece.
    null if the lens has neither; the source then has D_ls / D_s = 1.
    """
    critical: tuple[tuple[Point, ...], ...]
    """The points of each critical curve, in arcsec."""
    caustics: tuple[tuple[Point, ...], ...]
    """The points of each caustic and each cut, in arcsec."""
    left_out: tuple[str, ...]
    """
    The names of the pieces that are missing in the picture. These are
    masses of galaxies, which are only known in a setup.
    """


def view_lens(
        workspace: Workspace, request: LensRequest
) -> tuple[LensView, dict[str, np.ndarray]]:
    """
    Return the picture of a lens, and the arrays of its deflection.

    Hidden pieces deflect nothing, but still belong to the lens. For
    example, they can still give the redshift of the source.

    Raises
    ------
    NotFound
        If the project or the lens does not exist.
    Invalid
        If the lens or its values are not valid.
    """
    project, options = draft_options(workspace, request, 'lenses')
    given = given_values(project, request.content, request.values)
    hidden = request.hidden
    with input_errors():
        with paths_relative_to(project.path):
            made = Lens.load(dict(options))
        values = param_values(made, given.properties)
    values = {
        name: float(np.ravel(values[name])[0]) for name in made.pdescs()}
    # With a factor of 0, a hidden piece deflects nothing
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
    # The masses of galaxies are only known in a setup, so they are left
    # out here
    galaxies = {
        piece.galaxy(): _NoBending() for piece in made.pieces()
        if isinstance(piece, OfGalaxy)}

    def deflection(
            x: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        # The deflection for the source of the picture is the deflection
        # at D_ls / D_s = 1, multiplied by D_ls / D_s of the source
        ax, ay = made.deflection(
            SkyPoints(x, y, (0.0, 0.0)), values, factors, driver,
            galaxies)
        return np.asarray(ax) / view, np.asarray(ay) / view

    centre = request.centre or _fitted_centre(centres)
    half = request.half_width or _fitted_half(centres, centre, deflection)
    axis_x = np.linspace(centre[0] - half, centre[0] + half, request.size)
    axis_y = np.linspace(centre[1] - half, centre[1] + half, request.size)
    x, y = np.meshgrid(axis_x, axis_y)
    # This can fail because of the request, e.g. if deflection maps do
    # not cover the field
    with input_errors():
        ax, ay = deflection(x.ravel(), y.ravel())
    ax, ay = ax.reshape(x.shape), ay.reshape(x.shape)

    def mapping(
            x: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        # The lens equation, beta = theta - alpha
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
    A galaxy that deflects nothing (see GalaxyBending in
    gbkfit.lensing.pieces). It replaces a galaxy whose mass is a piece
    of the lens.
    """

    def deflection(
            self, points: SkyPoints
    ) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(np.shape(points.x)), np.zeros(np.shape(points.y))


def _fitted_centre(
        centres: Sequence[Point]
) -> Point:
    """
    Return the centre of a field that suits a lens, in arcsec. It is the
    middle of the centres of the pieces, or (0, 0) if no piece has a
    centre, e.g. in a lens with only a shear.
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
    Return the half-width of a field that suits a lens, in arcsec.

    The field shows the Einstein radius and the centres of all pieces.
    Its width is a round number (see _ROUND_FIELDS). The field is
    smaller if the deflection is not known everywhere in it.

    Parameters
    ----------
    centres : Sequence of tuple of float
        The centres of the pieces.
    centre : tuple of float
        The centre of the field.
    deflection : Callable
        The function that returns the deflection at points.
    """
    radius, reach = _einstein_radius(centre, deflection)
    half = _FIELD if radius is None else _FIELD_IN_EINSTEIN_RADII * radius
    for x, y in centres:
        half = max(half, 1.25 * math.hypot(x - centre[0], y - centre[1]))
    # The deflection must be known in the corners of the field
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
    Return the Einstein radius of a lens and the reach of its
    deflection, both in arcsec.

    The Einstein radius is measured along rays from the centre. On each
    ray, the outward deflection is larger than the distance close to the
    centre, and smaller far away. The radius is the distance where this
    changes, as at the ring of a round lens. The largest radius of all
    rays is returned, or None if there is none, e.g. for a shear.

    The reach is the distance up to which the deflection is known.
    Deflection maps cover only a part of the sky.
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
            # The deflection is not known at all points. Try again up to
            # half of the distance.
            radii = radii[radii <= radii[-1] / 2]
            if len(radii) < 2:
                return None, float(_RADII[0])
    outwards = (ax.reshape(x.shape) * np.cos(angles)
                + ay.reshape(y.shape) * np.sin(angles))
    # The radius on a ray is the first distance after the last point
    # whose deflection is larger than its distance. A ray without such a
    # point has no radius, and neither has a ray that ends with one.
    reaches = outwards > radii
    found = [
        radii[min(np.flatnonzero(ray)[-1] + 1, len(radii) - 1)]
        for ray in reaches if ray.any() and not ray[-1]]
    return (float(max(found)) if found else None), float(radii[-1])


def _round_field(field: float, up: bool) -> float:
    """
    Return the width of a field, rounded to one of _ROUND_FIELDS times a
    power of ten. The width is rounded up, or down if `up` is False.
    """
    power = 10.0 ** math.floor(math.log10(field))
    rounds = [r * power for r in (*_ROUND_FIELDS, 10)]
    if up:
        return next(r for r in rounds if r >= field * (1 - 1e-9))
    return max(r for r in rounds if r <= field * (1 + 1e-9))


def _points(line: np.ndarray) -> tuple[Point, ...]:
    """Return the points of a curve, rounded to 5 decimals."""
    return tuple(
        (round(x, 5), round(y, 5)) for x, y in line.tolist())


def _view_source(lens: Lens) -> float | None:
    """
    Return the redshift of the source for which a lens is drawn (see
    LensView.source_redshift). Return None if neither the lens nor a
    piece has a source redshift.
    """
    if (source := lens.source_redshift()) is not None:
        return source
    return next((
        source for piece in lens.pieces()
        if (source := lens.source_redshift_of(piece)) is not None), None)
