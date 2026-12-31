"""
Particles given in a table (e.g. the gas of a simulation), for mock data
of them (see Particles).
"""

import abc
import os.path
from collections.abc import Mapping, Sequence
from typing import Any, Self

import astropy.table
import astropy.units as u
import numpy as np

import gbkfit.units
from gbkfit.config import FilePath, check_options
from gbkfit.driver import DeviceArray, Driver
from gbkfit.io import read_column, read_table
from gbkfit.params import ParamScalarDesc, ParamValues
from ..geometries import Turn, disk_to_sky, geometry_pdesc
from ._host import (
    grid_pixels, line_spectra, line_window, optical_depths, sky_to_grid)
from ._maps import depth_planes, host_maps
from .base import Component, FrameParams, dump_name
from .lines import Band, Line
from .plan import (
    PIXEL_CENTRE, ComponentPlan, FieldsLayout, NativeGrid, PixelPoint,
    SceneTarget)
from .roles import ContinuumRole, Light, LineRole, light_pdescs, role_options
from .stage import ComponentState
from .tracers import LightSetup


__all__ = [
    'ContinuumParticles',
    'LineParticles',
    'Particles'
]


# The columns of the table of particles, and the optional one, with the
# units of the values of those without units (but the flux, in that of
# their light, see _flux)
_COLUMNS = ('x', 'y', 'z', 'vx', 'vy', 'vz', 'flux')
_SIGMA = 'sigma'
_UNITS = dict(
    x='arcsec', y='arcsec', z='arcsec', vx='km/s', vy='km/s', vz='km/s',
    sigma='km/s')

# The particles evaluated at once, and the values of the spectra of
# their lines at once (particles times the channels of their windows),
# which bound the memory of an evaluation (that of the spectra, about
# 180 MiB at most; besides the cube)
_CHUNK = 2 ** 16
_SPECTRA_SIZE = 2 ** 21


def read_particles(file: str) -> astropy.table.Table:
    """
    Read a table of particles (see Particles): a numpy file (npz) of its
    columns, by name, or a table of a format that read_table reads (e.g.
    FITS or ECSV), whose columns can have units.

    Raises
    ------
    ValueError
        If the file cannot be read.
    """
    try:
        if os.path.splitext(file)[1].lower() != '.npz':
            return read_table(file)
        with np.load(file) as arrays:
            return astropy.table.Table(
                {key: np.asarray(arrays[key]) for key in arrays})
    except (OSError, ValueError) as e:
        raise ValueError(f"cannot read the particles of {file}: {e}") from e


def _columns(
        table: Mapping[str, np.ndarray] | astropy.table.Table,
        flux_unit: u.UnitBase | None
) -> dict[str, np.ndarray]:
    """
    Return the columns of a table of particles (see Particles), as
    floats in their units (see _UNITS; the flux in flux_unit, if known,
    see _flux): those of columns with units of their own converted to
    them, and dispersions of 0 without the column sigma.

    Raises
    ------
    ValueError
        If a column is missing, or is in a unit that does not convert to
        its own (the flux of a light without a unit, in any), the
        columns are not of one length or have no particles, a value is
        not finite, or a dispersion is negative.
    """
    if isinstance(table, astropy.table.Table):
        table = {name: table[name] for name in table.colnames}
    if missing := [key for key in _COLUMNS if key not in table]:
        raise ValueError(
            f"the particles have no columns {missing} (see the component "
            f"particles)")
    names = (*_COLUMNS, *((_SIGMA,) if _SIGMA in table else ()))
    if len({len(table[key]) for key in names}) > 1:
        raise ValueError("the columns of the particles differ in length")
    table = astropy.table.Table({key: table[key] for key in names})
    columns = {
        key: read_column(table, key, _UNITS[key]).value
        for key in names if key != 'flux'}
    columns['flux'] = _flux(read_column(table, 'flux', None), flux_unit)
    if not len(columns['x']):
        raise ValueError("the table of the particles has no particles")
    if not all(np.all(np.isfinite(column)) for column in columns.values()):
        raise ValueError("the particles have values that are not finite")
    if np.any(columns.get(_SIGMA, 0) < 0):
        raise ValueError("the particles have negative dispersions")
    columns.setdefault(_SIGMA, np.zeros(len(columns['x'])))
    return columns


def _flux(flux: u.Quantity, unit: u.UnitBase | None) -> np.ndarray:
    """
    Return the flux of particles in the given unit (see Particles), if
    known: their values, if they have no unit.

    Raises
    ------
    ValueError
        If they have a unit, and that of their light is not known, or
        theirs does not convert to it.
    """
    if flux.unit == u.dimensionless_unscaled:
        return flux.value
    given = gbkfit.units.format_unit(flux.unit)
    if unit is None:
        raise ValueError(
            f"the flux of the particles is in {given!r}, but their light "
            f"has no unit: give their light its unit")
    try:
        return flux.to_value(unit)
    except u.UnitConversionError:
        raise ValueError(
            f"the flux of the particles is in {given!r}, which cannot be "
            f"converted to {gbkfit.units.format_unit(unit)!r} (that of "
            f"their light times arcsec2)") from None


def _sky(
        particles: dict[str, np.ndarray],
        params: ParamValues,
        turn: Turn | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Return the positions of particles on the sky (x and y), their depths
    along the line of sight (away from the viewer) and their velocities
    along it (without the systemic velocity), seen as a disk of their
    frame is (see transform_cpos_posa_incl_inverse and vp_disk_project),
    after the turn of their galaxy, if any.
    """
    if turn is None:
        x, y, depth = disk_to_sky(
            particles['x'], particles['y'], particles['z'], params['xpos'],
            params['ypos'], params['posa'], params['incl'])
        incl = np.radians(params['incl'])
        velocity = particles['vy'] * np.sin(incl) \
            + particles['vz'] * np.cos(incl)
        return x, y, depth, velocity
    x, y, depth = _sky_vectors(particles, 'xyz', params, turn)
    velocity = _sky_vectors(particles, ('vx', 'vy', 'vz'), params, turn)[2]
    return x + params['xpos'], y + params['ypos'], depth, velocity


def _sky_vectors(
        particles: dict[str, np.ndarray],
        columns: Sequence[str],
        params: ParamValues,
        turn: Turn | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return vectors of particles, of the three columns of their parts in
    the frame of the particles, along x and y on the sky and along the
    line of sight (away from the viewer), after the turn of their
    galaxy, if any.
    """
    vectors = disk_to_sky(
        *(particles[name] for name in columns), 0, 0,
        params['posa'], params['incl'])
    return vectors if turn is None else turn.vectors(*vectors)


def _grid_vectors(
        particles: dict[str, np.ndarray],
        params: ParamValues,
        turn: Turn | None,
        grid: NativeGrid
) -> np.ndarray:
    """
    Return the velocities of particles as vectors of the grid (of shape
    (3, n)): along its x and y axes and the line of sight (away from the
    viewer), without the systemic velocity, as the kernels have those of
    the disks (gmodel_vector_to_grid).
    """
    vx, vy, vz = _sky_vectors(
        particles, ('vx', 'vy', 'vz'), params, turn)
    return np.stack([*sky_to_grid(vx, vy, grid), vz])


def _pixels(
        x: np.ndarray, y: np.ndarray, grid: NativeGrid
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return the pixels that hold positions on the sky: the points that
    are on the grid, and the x and y of their pixels. (Not shared by the
    four pixels around, as a point is: that would smooth their light by
    a pixel.)
    """
    px, py = (np.floor(p + 0.5) for p in grid_pixels(x, y, grid))
    size_x, size_y = grid['spat_size'][:2]
    points = np.flatnonzero(
        (px >= 0) & (px < size_x) & (py >= 0) & (py < size_y))
    return points, px[points].astype(int), py[points].astype(int)


def _add_lines(
        cube: np.ndarray,
        centres: np.ndarray,
        sigmas: np.ndarray,
        fluxes: np.ndarray,
        pixels: np.ndarray,
        grid: NativeGrid
) -> None:
    """
    Add lines to a spectral cube of the grid (flat): of the given
    centres and dispersions (km/s) and fluxes, each in its pixel (its
    index in a channel), in windows about their centres
    (see line_spectra), in slices of at most _SPECTRA_SIZE values.
    """
    half = line_window(sigmas, grid)
    npixels = grid['spat_size'][0] * grid['spat_size'][1]
    count = max(1, _SPECTRA_SIZE // (2 * half + 1))
    for start in range(0, len(centres), count):
        part = slice(start, start + count)
        spectra, channels = line_spectra(
            centres[part], sigmas[part], half, grid)
        kept = channels >= 0
        voxels = channels * npixels + pixels[part, None]
        values = fluxes[part, None] * spectra
        cube += np.bincount(voxels[kept], values[kept], minlength=cube.size)


class ParticlesPlan(ComponentPlan):
    """
    The evaluation of a Particles component: of each particle in the
    pixel that holds it, at its depth and velocity (see Particles), in
    numpy on the host, then added to the outputs on the device. Its
    extra outputs are those of the disks (see HostMaps).
    """

    def __init__(
            self,
            driver: Driver,
            dtype: np.dtype,
            particles: dict[str, np.ndarray],
            opacity_ratios: np.ndarray | None,
            light: LightSetup,
            turn: Turn | None
    ):
        self._driver = driver
        self._dtype = np.dtype(dtype)
        self._particles = particles
        self._opacity_ratios = opacity_ratios
        self._light = light
        self._turn = turn
        # Whether they are seen on a spectral axis, at the velocities of
        # their lines (an image sees them still)
        self._spectral = light.lines is not None

    def line_values(self, params: ParamValues) -> np.ndarray:
        return self._light.line_values(params)

    def samples_points(self) -> bool:
        # Each particle is in the pixel that holds it
        return False

    def evaluate_emission(
            self,
            params: ParamValues,
            grid: NativeGrid,
            outputs: dict[str, DeviceArray | None],
            out_extra: dict[str, Any] | None,
            state: ComponentState | None,
            point: PixelPoint = PIXEL_CENTRE
    ) -> None:
        driver = self._driver
        image = outputs.get('image')
        scube = outputs.get('scube')
        odata = outputs.get('odata')
        if odata is not None:
            odata = driver.mem_copy_d2h(odata)
        size_x, size_y = grid['spat_size'][:2]
        area = grid['spat_step'][0] * grid['spat_step'][1]
        # The flux of each line, or of the image, times the weight
        rows = self.line_values(params) * (1, 1, point.weight)
        npixels = size_x * size_y
        h_image = np.zeros(npixels) if image is not None else None
        h_scube = np.zeros(grid['spec_size'] * npixels) \
            if scube is not None else None
        maps = host_maps(grid, outputs, out_extra, self._spectral)
        n = len(self._particles['flux'])
        for start in range(0, n, _CHUNK):
            chunk = {
                key: column[start:start + _CHUNK]
                for key, column in self._particles.items()}
            x, y, depth, velocity = _sky(chunk, params, self._turn)
            points, xs, ys = _pixels(x, y, grid)
            sigmas = chunk[_SIGMA]
            # The surface brightness of each particle on the grid, and
            # the fraction of the light of each row that the opacity in
            # front of it lets through (npoints, nrows)
            light = chunk['flux'][points] / area
            transmission = np.ones((len(points), len(rows))) \
                if odata is None else np.exp(-(
                    self._opacity_ratios @ optical_depths(
                        odata, depth[points], grid, (ys, xs))).T)
            if maps is not None:
                # Its light after the opacity: that of its first row,
                # as the kernels have it
                maps.add(
                    xs, ys, depth[points], light,
                    light * transmission[:, 0],
                    **self._motion(chunk, params, grid, points, velocity))
            pixels = ys * size_x + xs
            if h_image is not None:
                h_image += np.bincount(
                    pixels, light * rows[0, 2] * transmission[:, 0],
                    minlength=npixels)
            if h_scube is None:
                continue
            for row, (offset, scale, flux) in enumerate(rows):
                _add_lines(
                    h_scube,
                    offset + scale * (params['vsys'] + velocity[points]),
                    scale * sigmas[points],
                    light * flux * transmission[:, row], pixels, grid)
        if image is not None:
            target = image.reshape(-1, *image.shape[-2:])[0]
            driver.math_add(target, driver.mem_copy_h2d(
                h_image.reshape(size_y, size_x).astype(self._dtype)),
                out=target)
        if scube is not None:
            driver.math_add(scube, driver.mem_copy_h2d(
                h_scube.reshape(scube.shape).astype(self._dtype)), out=scube)
        if maps is not None:
            maps.collect(driver, self._dtype, outputs, out_extra)

    def _motion(
            self,
            chunk: dict[str, np.ndarray],
            params: ParamValues,
            grid: NativeGrid,
            points: np.ndarray,
            velocity: np.ndarray
    ) -> dict[str, Any]:
        """
        Return the motion of the given points of a chunk of the
        particles for their maps (see HostMaps.add), if they move (a
        spectral axis sees their lines), of their velocities on the line
        of sight (without the systemic velocity, see _sky).
        """
        if not self._spectral:
            return {}
        return dict(
            velocity=params['vsys'] + velocity[points],
            vector=_grid_vectors(
                chunk, params, self._turn, grid)[:, points],
            dispersion=chunk[_SIGMA][points])

    def fields_layout(self) -> FieldsLayout:
        return FieldsLayout(layer=False, nslots=3)

    def evaluate_fields(
            self,
            params: ParamValues,
            grid: NativeGrid,
            fields: DeviceArray,
            out_extra: dict[str, Any] | None,
            state: ComponentState | None,
            point: PixelPoint = PIXEL_CENTRE
    ) -> None:
        # The particles of each voxel as one line, of their moments:
        # their light j, its mean velocity v and its dispersion s (that
        # of their velocities and their own; as the clouds of a Monte
        # Carlo disk)
        size_x, size_y, size_z = grid['spat_size']
        nvoxels = size_x * size_y * size_z
        sums = np.zeros((4, nvoxels))
        area = grid['spat_step'][0] * grid['spat_step'][1]
        maps = host_maps(grid, {}, out_extra, self._spectral)
        for start in range(0, len(self._particles['flux']), _CHUNK):
            chunk = {
                key: column[start:start + _CHUNK]
                for key, column in self._particles.items()}
            x, y, depth, velocity = _sky(chunk, params, self._turn)
            points, xs, ys = _pixels(x, y, grid)
            if maps is not None:
                maps.add(
                    xs, ys, depth[points], chunk['flux'][points] / area,
                    **self._motion(chunk, params, grid, points, velocity))
            # The plane of each in the slab of the grid
            zs = depth_planes(depth[points], grid)
            kept = (zs >= 0) & (zs < size_z)
            index = (zs[kept] * size_y + ys[kept]) * size_x + xs[kept]
            light = chunk['flux'][points][kept] / area
            # Their velocities and dispersions; none in an image
            v, s2 = 0, 0
            if self._spectral:
                v = (params['vsys'] + velocity[points])[kept]
                s2 = chunk[_SIGMA][points][kept] ** 2
            for i, values in enumerate(
                    (light, light * v, light * v ** 2, light * s2)):
                sums[i] += np.bincount(index, values, minlength=nvoxels)
        j, jv, jv2, js2 = sums
        with np.errstate(divide='ignore', invalid='ignore'):
            v = np.where(j > 0, jv / j, 0)
            s = np.where(
                j > 0, np.sqrt(np.maximum(jv2 / j - v ** 2 + js2 / j, 0)), 0)
        layout = self.fields_layout()
        self._driver.mem_copy_h2d(
            np.stack([j, v, s]).reshape(layout.shape(grid)).astype(
                self._dtype), fields)
        if maps is not None:
            maps.collect(self._driver, self._dtype, {}, out_extra)


class Particles(Component, abc.ABC):
    """
    Particles given in a table (e.g. the gas or the stars of a
    simulation), each the light of a point at its position, moving at
    its velocity: the base of the particles of lines (LineParticles) and
    of a continuum (ContinuumParticles). They are for mock data of them,
    which other models then fit. Each is in the pixel
    that holds it (so that a pixel has the light of the particles in
    it), as surface brightness (as a point component, see PointPlan),
    with its lines (emission lines) each a Gaussian of its dispersion;
    on a grid with a depth axis, the opacity in front of its depth dims
    it. In the march of radiative transfer, the particles of each voxel
    are one line, of their moments (as the clouds of a Monte Carlo
    disk).

    The table has the columns x, y, z (arcsec), vx, vy, vz (km/s) and
    flux (in the unit of its light times arcsec^2, as that of a point;
    of its first line, or of its band), and optionally sigma (km/s, the
    dispersion of the lines of each particle; 0 without); columns with
    units of their own are converted to these (positions as angles on
    the sky: the components of a galaxy do not take its distance). They
    are in the frame of the galaxy, z along
    its spin axis, seen as a disk of that frame is (see the disks): at
    the centre (xpos, ypos), the position angle posa (of the +x axis of
    the frame) and the inclination incl, with the velocity along the
    line of sight vsys + vy sin(incl) + vz cos(incl). Its parameters:
    xpos, ypos, posa, incl, vsys, and the flux ratios of its lines or
    bands (see Lines and Bands). They always move: a spectral axis sees
    their lines, or with the tracer losvd, the velocities of their
    continuum (e.g. the stars of a simulation).

    Configurations give the table by its file (see from_file): a FITS
    table, an ECSV file or a numpy file (npz) of its columns. One made
    from a table in Python has no configuration (see dump).

    Parameters
    ----------
    particles : Table or Mapping of str to ndarray
        The table of the particles: its columns, by name (with units or
        not, e.g. Quantities).
    name : str, optional
        Its name (see Component).

    Raises
    ------
    ValueError
        If the table is invalid, or the lines are not valid.
    """

    shape_name = 'particles'
    shape_title = 'Particles'

    config_titles = dict(file='File')

    @classmethod
    def _of_file(cls, file: FilePath, *options: Any) -> Self:
        """
        Return particles of a table file (see from_file), with the other
        options of the constructor of the type.

        Raises
        ------
        ValueError
            If the file cannot be read, or the particles are not valid.
        """
        particles = cls(read_particles(file), *options)
        particles._file = file
        return particles

    def dump(self) -> dict[str, Any]:
        if self._file is None:
            raise TypeError(
                "the particles were made from a table in Python, which has "
                "no configuration; make them from a file (see from_file)")
        return (
            dict(type=self.type())
            | dump_name(self)
            | dict(file=self._file)
            | role_options(self.light(), None))

    def __init__(
            self,
            *,
            particles: Mapping[str, np.ndarray] | astropy.table.Table,
            light: Light,
            name: str | None
    ):
        # The options are checked by the constructor of the subclass
        super().__init__(name=name, light=light)
        # The file of those made from a file: their configuration;
        # see from_file and dump
        self._file: str | None = None
        unit = light.unit()
        self._particles = _columns(
            particles, None if unit is None else unit * u.arcsec ** 2)
        own = {
            name: geometry_pdesc(name)
            for name in ('xpos', 'ypos', 'posa', 'incl', 'vsys')}
        self._pdescs = own | light_pdescs(own, light)

    def file(self) -> str | None:
        """Return the file of its table, if made from a file."""
        return self._file

    def needs_depth(self, spectral: bool) -> bool:
        return False

    def moves(self) -> bool:
        # Every particle moves at its velocity
        return True

    def frame_params(self) -> FrameParams:
        return FrameParams('xpos', 'ypos', 'vsys', 'posa', 'incl')

    def pdescs(self) -> dict[str, ParamScalarDesc]:
        return self._pdescs

    def gives_flux(self) -> bool:
        return True

    def flux(self, params: ParamValues, state: ComponentState | None) -> float:
        return float(np.sum(self._particles['flux']))

    def bounding_radius(self) -> float:
        """
        Return the distance of its farthest particle from its centre:
        the radius of its sphere (see Bounded).
        """
        return float(np.sqrt(np.max(
            self._particles['x'] ** 2 + self._particles['y'] ** 2
            + self._particles['z'] ** 2)))

    def extent_cut(self, params: ParamValues) -> None:
        """Return None: its sphere holds all its light (see Bounded)."""
        return None

    def light_depth(self, params: ParamValues) -> None:
        """Return None: each particle is in a voxel (see Bounded)."""
        return None

    def plan(
            self,
            target: SceneTarget,
            emits: bool,
            opacity_ratios: np.ndarray | None,
            redshift: float,
            turn: Turn | None = None
    ) -> ParticlesPlan:
        # It always emits: it has no opacity, so that a plan of it that
        # does not emit, which would take no unit of the data, is not
        # made. Behind a lens too: many particles sample their light on
        # the source plane, as the clouds of a disk do (a point is one
        # pixel there, see Point.plan)
        setup = target.view.setup(
            self.light(), target.spectral, target.data_unit, redshift)
        return ParticlesPlan(
            target.driver, target.dtype, self._particles, opacity_ratios,
            setup, turn)


class LineParticles(LineRole, Particles):
    """
    Particles of a table that emit lines (e.g. the gas of a simulation).
    Configurations give their table by its file (see from_file).

    See Particles and LineRole.
    """

    config_constructors = ('from_file',)

    @staticmethod
    def type() -> str:
        return 'line_particles'

    @staticmethod
    def type_title() -> str:
        return 'Particles of lines'

    @classmethod
    def from_file(
            cls,
            file: FilePath,
            lines: str | Line | Sequence[str | Line] | None = None,
            unit: str | u.UnitBase | None = None,
            name: str | None = None
    ) -> LineParticles:
        """
        Make particles of lines of a table file (see Particles for the
        options).

        Parameters
        ----------
        file : str
            The table of the particles: a FITS table, an ECSV file or a
            numpy file (npz) of its columns (see read_particles).

        Raises
        ------
        ValueError
            If the file cannot be read, or the particles are not valid.
        """
        check_options(LineParticles.from_file, locals())
        return cls._of_file(file, lines, unit, name)

    def __init__(
            self,
            particles: Mapping[str, np.ndarray] | astropy.table.Table,
            lines: str | Line | Sequence[str | Line] | None = None,
            unit: str | u.UnitBase | None = None,
            name: str | None = None
    ):
        check_options(LineParticles.__init__, locals())
        super().__init__(
            particles=particles, light=self.make_light(lines, unit),
            name=name)


class ContinuumParticles(ContinuumRole, Particles):
    """
    Particles of a table that emit a continuum (e.g. the stars of a
    simulation). Configurations give their table by its file
    (see from_file).

    See Particles and ContinuumRole.
    """

    config_constructors = ('from_file',)

    @staticmethod
    def type() -> str:
        return 'continuum_particles'

    @staticmethod
    def type_title() -> str:
        return 'Particles of continuum'

    @classmethod
    def from_file(
            cls,
            file: FilePath,
            bands: str | Band | Sequence[str | Band] | None = None,
            unit: str | u.UnitBase | None = None,
            name: str | None = None
    ) -> ContinuumParticles:
        """
        Make particles of a continuum of a table file (see Particles for
        the options).

        Parameters
        ----------
        file : str
            The table of the particles: a FITS table, an ECSV file or a
            numpy file (npz) of its columns (see read_particles).

        Raises
        ------
        ValueError
            If the file cannot be read, or the particles are not valid.
        """
        check_options(ContinuumParticles.from_file, locals())
        return cls._of_file(file, bands, unit, name)

    def __init__(
            self,
            particles: Mapping[str, np.ndarray] | astropy.table.Table,
            bands: str | Band | Sequence[str | Band] | None = None,
            unit: str | u.UnitBase | None = None,
            name: str | None = None
    ):
        check_options(ContinuumParticles.__init__, locals())
        super().__init__(
            particles=particles, light=self.make_light(bands, unit),
            name=name)
