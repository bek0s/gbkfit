"""
The orbits of stars in the gravity of a galaxy (e.g. of the
Schwarzschild models of spheroids): the potential of the gravity as a
table (PotentialTable, see potential_table), and the integration of
orbits in it and their records, as they are seen in cells of a spheroid
and in targets of the sky (OrbitIntegrator, on the native kernels).
"""

import dataclasses
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import scipy.interpolate
import scipy.sparse

from gbkfit.driver import DeviceArray, Driver
from .gravity.gravities import GravityField


__all__ = [
    'OrbitIntegrator',
    'OrbitRecords',
    'PotentialTable',
    'SkyGrid',
    'potential_at',
    'potential_table'
]


# The most memory of the samples that an integrator keeps of its orbits
# (bytes; see OrbitIntegrator): all of them in one go, unless it would
# take more (the integration of a chunk lasts as long as its longest
# orbit)
_SAMPLES_MEMORY = 2 ** 30
# How close a potential and the velocities of the starts must be to
# those of the last integration times a factor (and its root) for its
# orbits to serve, faster (see OrbitIntegrator.integrate), relative to
# the largest of each quantity of the table: its accuracy (its
# derivatives along b come from quadratures of the forces off the plane,
# linear in the mass to 1e-8), far below what changes an orbit
_SCALE_TOLERANCE = 1e-7


@dataclasses.dataclass(frozen=True)
class PotentialTable:
    """
    The potential of the gravity of a galaxy in the frame of a spheroid,
    as the orbit kernels take it (see potential_table): on the radii
    r = exp(lnr_zero + i lnr_step) (arcsec) and the angles from the
    plane b = j pi / (2 (nb - 1)), the potential ((km/s)^2) and its
    derivatives along ln r, b and both: an array of shape (nr, nb, 4).
    """
    lnr_zero: float
    lnr_step: float
    values: np.ndarray


def potential_table(
        field: GravityField,
        kpc_per_arcsec: float,
        radii: tuple[float, float],
        nr: int,
        nb: int
) -> PotentialTable:
    """
    Return the potential of the gravity of a galaxy as a table
    (see PotentialTable), from its forces, on nr radii geometric between
    two (arcsec) and nb angles from the plane (2 for spherical gravity).

    The derivatives along ln r and b are those of the forces at the
    nodes, that along both a cubic spline of the second along ln r. The
    potential is their integral by cubic splines: from the last radius
    in the plane, where it is that of a point of the force there (0 at
    infinity, as the kernels take it beyond the table), along b, then
    inwards along ln r.

    Parameters
    ----------
    field : GravityField
        The gravity, in kpc (its forces off the plane).
    kpc_per_arcsec : float
        The kpc in an arcsec at the distance of the galaxy.
    radii : tuple of float
        The first and the last radius of the table (arcsec).
    nr, nb : int
        The number of the radii and of the angles, at least 2 each.

    Returns
    -------
    PotentialTable
        The table.

    Raises
    ------
    ValueError
        If nr or nb is less than 2.
    """
    if nr < 2 or nb < 2:
        raise ValueError("a potential table needs 2 radii and 2 angles")
    lnr = np.linspace(np.log(radii[0]), np.log(radii[1]), nr)
    b = np.linspace(0, np.pi / 2, nb)
    r = np.exp(lnr)[:, None]
    k = kpc_per_arcsec
    # The forces per arcsec
    force_R, force_z = (
        force * k for force in field.forces(
            r * np.cos(b) * k, r * np.sin(b) * k))
    phi_u = -r * (force_R * np.cos(b) + force_z * np.sin(b))
    phi_b = r * (force_R * np.sin(b) - force_z * np.cos(b))
    # 0 in the plane and on the axis, by symmetry
    phi_b[:, [0, -1]] = 0
    phi_ub = scipy.interpolate.CubicSpline(lnr, phi_b, axis=0)(lnr, 1)
    outer = -phi_u[-1, 0] + scipy.interpolate.CubicSpline(
        b, phi_b[-1]).antiderivative()(b)
    inward = scipy.interpolate.CubicSpline(
        lnr, phi_u, axis=0).antiderivative()
    phi = outer - (inward(lnr[-1]) - inward(lnr))
    return PotentialTable(
        float(lnr[0]), float(lnr[1] - lnr[0]),
        np.stack((phi, phi_u, phi_b, phi_ub), axis=-1))


@dataclasses.dataclass(frozen=True)
class SkyGrid:
    """
    A grid of cells of the sky and the targets that a point in each cell
    gives its light to: the map of the sky (arcsec, of the frame of the
    galaxy) to the cells, an array of shape (2, 3) (a point (x, y) is in
    the cell (floor(cx), floor(cy)) of (cx, cy) = cells @ (x, y, 1)),
    its shape (ny, nx), and shares, a sparse array of shape (ny nx,
    ntargets): the share of each target in the light of a point in cell
    (x, y), at row y nx + x (e.g. of the Voronoi bins of an observation,
    after its PSF).
    """
    cells: np.ndarray
    shape: tuple[int, int]
    shares: scipy.sparse.csr_array


@dataclasses.dataclass(frozen=True)
class OrbitRecords:
    """
    The records of orbits (see OrbitIntegrator.integrate), each
    optional: the time fraction of each orbit in each cell (an array of
    shape (norbits, ncell_r, ncell_b)); its moments in each target of
    the sky (of shape (norbits, ntargets, order + 2): its light, and
    gamma h_n for n in [0, order] of its velocities, see the native
    OrbitArgs); the spectrum of the light of the orbits in each target
    (of shape (nchannels, ntargets)); and the steps of the integration
    of each orbit and its energy ((km/s)^2) at its start and its end (of
    shape (n, 2)). With twins, orbit 2k + 1 of the cells and the moments
    is orbit 2k reversed in time, both of start k. The moments of the
    light of all the orbits in each cell (of shape (ncell_r, ncell_b,
    9): the light, and its sums of v_r, v_R, v_phi, v_r^2, v_theta^2,
    v_phi^2, v_R^2 and v_z^2; see the native OrbitArgs) are optional
    too.
    """
    cells: np.ndarray | None
    moments: np.ndarray | None
    spectra: np.ndarray | None
    steps: np.ndarray
    energies: np.ndarray
    cell_moments: np.ndarray | None = None


class OrbitIntegrator:
    """
    The integration of orbits in the potential of a galaxy and their
    records (see the native OrbitArgs), on the device of a driver: each
    orbit for some turns of the circular orbit of its energy, in steps
    of DOP853 (the 8th-order Runge-Kutta method of Dormand and Prince,
    as FORSTAND) of errors at most the given tolerance (relative to the
    length of the position and of the velocity), at most max_steps of
    them (taken or taken again), recorded at nsamples times, on the sky
    in 2 nphi copies (turned about the axis and mirrored about the
    plane), and with twins reversed in time too. It records the time of
    each orbit in cells (and, of the light of all, its moments there),
    and in the targets of the sky its moments in their series (with an
    order) or the spectrum of all their light (with channels), or both.
    It keeps the samples of the orbits from their integration to their
    recording: 6 values each, at most 1 GiB (e.g. 480 MB for 10000
    orbits of 2000 samples in float32).

    The orbits of a potential s Phi from starts of velocities sqrt(s) v
    are those of Phi from v, faster by sqrt(s) (for the same turns):
    when the potential and the starts are those of its last integration
    so (e.g. a mass-to-light ratio that scales all the mass, or a new
    geometry, s = 1), and it keeps the samples of all the orbits, it
    records those again with their velocities times sqrt(s), without
    integrating them: exact, and without the noise of chaotic orbits
    integrated anew.

    Parameters
    ----------
    driver : Driver
        The driver.
    dtype : np.dtype
        The precision of its arrays and of the integration.
    norbits : int
        The number of the orbits integrated.
    tolerance : float
        The tolerance of the error of each step (relative).
    max_steps : int
        The most steps of an orbit.
    nsamples : int
        The number of the records of an orbit in time.
    nphi : int
        The number of its turned copies on the sky.
    twins : bool
        Whether each orbit is also recorded reversed in time.
    cells : tuple of int, optional
        The number of the cells along the radius and the angle from the
        plane (their edges are those of each integration).
    sky : sequence of SkyGrid, optional
        The grids of the sky, their targets one after the other.
    order : int, optional
        The highest order of the Gauss-Hermite series of the targets,
        for the moments of the orbits.
    nchannels : int, optional
        The number of the channels of the spectra of the targets.
    cell_moments : bool, optional
        Whether to record the moments of the light of the orbits in the
        cells.

    Raises
    ------
    ValueError
        If the shares of a grid are not one row per cell, a sky goes
        without moments or spectra, or the moments of the cells go
        without cells.
    """

    def __init__(
            self,
            driver: Driver,
            dtype: npt.DTypeLike,
            norbits: int,
            *,
            tolerance: float,
            max_steps: int,
            nsamples: int,
            nphi: int,
            twins: bool,
            cells: tuple[int, int] | None = None,
            sky: Sequence[SkyGrid] = (),
            order: int | None = None,
            nchannels: int | None = None,
            cell_moments: bool = False
    ):
        if bool(sky) != (order is not None or nchannels is not None):
            raise ValueError(
                "a sky goes with the moments of the orbits or their spectra")
        if cell_moments and cells is None:
            raise ValueError("the moments of the cells go with cells")
        self._driver = driver
        self._dtype = np.dtype(dtype)
        self._orbits = driver.native_class('Orbits', dtype)
        self._norbits = norbits
        self._options = dict(
            tolerance=tolerance, max_steps=max_steps, nsamples=nsamples,
            nphi=nphi, twins=twins)
        self._order = order
        recorded = norbits * (2 if twins else 1)

        def device(
                array: npt.ArrayLike, dtype: npt.DTypeLike
        ) -> DeviceArray:
            return driver.mem_copy_h2d(np.ascontiguousarray(array, dtype))

        def words(size: int, two: bool) -> DeviceArray:
            array = driver.mem_alloc_d((size, 2 if two else 1), np.uint64)
            driver.mem_fill(array, 0)
            return array

        # The spectra and the moments of the cells add up in fixed point
        # (see the native OrbitArgs): in words, two for float64 and for
        # the moments (weighted by velocities), else one, and a flag of
        # a term out of range
        self._sums_bad = None
        if (cells is not None and cell_moments) or nchannels is not None:
            self._sums_bad = driver.mem_alloc_d((1,), np.int32)
            driver.mem_fill(self._sums_bad, 0)

        self._cell_shape = cells
        self._cells = None
        self._cell_moments = None
        self._cell_moments_sums = None
        if cells is not None:
            self._cells = driver.mem_alloc_d((recorded, *cells), dtype)
            if cell_moments:
                self._cell_moments = driver.mem_alloc_d((*cells, 9), dtype)
                self._cell_moments_sums = words(
                    cells[0] * cells[1] * 9, two=True)

        self._sky = None
        self._grids = ()
        self._moments = None
        self._spectra = None
        self._spectra_sums = None
        if sky:
            shares = [scipy.sparse.csr_array(grid.shares) for grid in sky]
            if any(s.shape[0] != grid.shape[0] * grid.shape[1]
                   for s, grid in zip(shares, sky)):
                raise ValueError(
                    "the shares of a sky grid need a row for each cell")
            first_cells = np.cumsum([0] + [len(s.indptr) for s in shares])
            first_entries = np.cumsum([0] + [s.nnz for s in shares])
            first_targets = np.cumsum([0] + [s.shape[1] for s in shares])
            ntargets = int(first_targets[-1])
            self._grids = tuple(np.asarray(grid.cells, float) for grid in sky)
            self._sky = dict(
                grid_sizes=device(
                    [grid.shape[::-1] for grid in sky], np.int32),
                grid_cells=device(first_cells[:-1], np.int64),
                offsets=device(np.concatenate([
                    s.indptr + first for s, first
                    in zip(shares, first_entries)]), np.int64),
                targets=device(np.concatenate([
                    s.indices + first for s, first
                    in zip(shares, first_targets)]), np.int32),
                shares=device(
                    np.concatenate([s.data for s in shares]), dtype))
            if order is not None:
                self._moments = driver.mem_alloc_d(
                    (recorded, ntargets, order + 2), dtype)
            if nchannels is not None:
                self._spectra = driver.mem_alloc_d(
                    (nchannels, ntargets), dtype)
                self._spectra_sums = words(
                    nchannels * ntargets, two=self._dtype == np.float64)

        # The potential, the starts and the turns of the last
        # integration, on the host, see _velocity_scale
        self._last: tuple[PotentialTable, np.ndarray, float] | None = None
        self._steps = driver.mem_alloc_d((norbits,), np.int32)
        self._energies = driver.mem_alloc_d((norbits, 2), dtype)
        # The samples of the orbits, from their integration to their
        # recording: of all of them, or as many as _SAMPLES_MEMORY
        # holds
        nchunk = _SAMPLES_MEMORY // (nsamples * 6 * self._dtype.itemsize)
        self._samples = driver.mem_alloc_d(
            (min(norbits, max(nchunk, 1)), nsamples, 6), dtype)

    def integrate(
            self,
            table: PotentialTable,
            starts: np.ndarray,
            turns: float,
            geometry: tuple[float, float],
            cell_edges: tuple[np.ndarray, np.ndarray] | None = None,
            centres: np.ndarray | None = None,
            series: tuple[np.ndarray, np.ndarray] | None = None,
            light: np.ndarray | None = None,
            channels: tuple[float, float] | None = None
    ) -> OrbitRecords:
        """
        Integrate the orbits and record them.

        Parameters
        ----------
        table : PotentialTable
            The potential.
        starts : np.ndarray
            The start of each orbit, an array of shape (norbits, 6): x,
            y, z (arcsec) and vx, vy, vz (km/s), in the frame of the
            spheroid.
        turns : float
            How long each orbit is integrated, in periods of the
            circular orbit of its energy in the plane.
        geometry : tuple of float
            The position angle and the inclination of the spheroid
            (degrees).
        cell_edges : tuple of np.ndarray, optional
            The edges of the cells, increasing (as many as its cells,
            with cells only): radii (arcsec) and angles from the plane
            (radians, within [0, pi / 2]).
        centres : np.ndarray, optional
            The centre of the spheroid in the sky of each grid (an array
            of shape (ngrids, 2): x, y), with a sky only.
        series : tuple of np.ndarray, optional
            The mean and the dispersion (km/s) of the Gauss-Hermite
            series of each target of the sky, with its moments only.
        light : np.ndarray, optional
            The light of each orbit (of each twin after its orbit), with
            spectra or the moments of the cells only.
        channels : tuple of float, optional
            The map of the velocities (km/s, relative to that of the
            centre) to the channels of the spectra, with spectra only: a
            velocity v is in the channel
            floor(channels[0] v + channels[1]).

        Returns
        -------
        OrbitRecords
            The records, on the host.

        Raises
        ------
        ValueError
            If the starts are not one for each orbit, or the edges, the
            centres, the series, the light or the channels are given
            without what they go with, or missing with it.
        """
        driver, dtype = self._driver, self._dtype
        if (cell_edges is None) != (self._cell_shape is None) \
                or cell_edges is not None and tuple(
                    len(edges) - 1 for edges in cell_edges) \
                != self._cell_shape:
            raise ValueError(
                f"the integrator has cells of the shape {self._cell_shape}; "
                f"give their edges (only)")
        if (centres is None) != (self._sky is None) \
                or (series is None) != (self._moments is None) \
                or (channels is None) != (self._spectra is None) \
                or (light is None) != (self._spectra is None
                                       and self._cell_moments is None):
            raise ValueError(
                "the centres of the grids go with a sky, the series of the "
                "targets with moments, the channels with spectra, and the "
                "light with spectra or the moments of the cells")
        if len(starts) != self._norbits:
            raise ValueError(
                f"the integrator has {self._norbits} orbits; it is given "
                f"{len(starts)} starts")

        def device(array: npt.ArrayLike) -> DeviceArray:
            return driver.mem_copy_h2d(np.ascontiguousarray(array, dtype))

        sky = dict.fromkeys((
            'grid_sizes', 'grids', 'grid_cells', 'offsets', 'targets',
            'shares', 'target_v', 'target_s', 'light'))
        if self._sky is not None:
            # The maps of the grids from the centre of the spheroid
            grids = [
                np.column_stack((
                    cells[:, :2], cells[:, 2] + cells[:, :2] @ centre))
                for cells, centre in zip(self._grids, centres)]
            sky |= self._sky | dict(
                grids=device([grid.ravel() for grid in grids]))
        if series is not None:
            sky |= dict(
                target_v=device(series[0]), target_s=device(series[1]))
        if light is not None:
            sky |= dict(light=device(light))
        light_total = 0.0 if light is None else float(np.abs(light).sum())
        for added in (self._spectra, self._cell_moments):
            if added is not None:
                driver.mem_fill(added, 0)
        cell_r, cell_b = (None, None) if cell_edges is None else (
            device(edges) for edges in cell_edges)
        scale = self._velocity_scale(table, starts, turns)
        self._orbits.integrate(
            table=device(table.values),
            range=device([table.lnr_zero, table.lnr_step]),
            starts=device(starts), turns=turns,
            record_only=scale is not None, velocity_scale=scale or 1.0,
            **self._options, posa=geometry[0], incl=geometry[1],
            cell_r=cell_r, cell_b=cell_b, cells=self._cells,
            **sky, order=self._order or 0, moments=self._moments,
            light_total=light_total,
            channel_scale=0 if channels is None else channels[0],
            channel_offset=0 if channels is None else channels[1],
            spectra=self._spectra, cell_moments=self._cell_moments,
            spectra_sums=self._spectra_sums,
            cell_moments_sums=self._cell_moments_sums,
            sums_bad=self._sums_bad,
            steps=self._steps, energies=self._energies,
            samples=self._samples)

        if scale is None:
            self._last = (table, np.array(starts, dtype=float), turns)

        def host(array: DeviceArray | None) -> np.ndarray | None:
            return None if array is None else driver.mem_copy_d2h(array)
        # The energies of the orbits recorded again: those of their
        # integration times the factor of the potential
        return OrbitRecords(
            cells=host(self._cells), moments=host(self._moments),
            spectra=host(self._spectra), steps=host(self._steps),
            energies=host(self._energies) * (scale or 1.0) ** 2,
            cell_moments=host(self._cell_moments))

    def _velocity_scale(
            self, table: PotentialTable, starts: np.ndarray, turns: float
    ) -> float | None:
        """
        Return the factor of the velocities of the orbits of its last
        integration that makes them the orbits of the given potential,
        starts and turns, if it keeps the samples of all of them:
        sqrt(s), if the potential is that of the last integration times
        s, and the starts are its starts with their velocities times
        sqrt(s) (see the class); else None (the orbits are integrated).
        """
        if self._last is None or len(self._samples) < self._norbits:
            return None
        last_table, last_starts, last_turns = self._last
        starts = np.asarray(starts, dtype=float)
        if (turns != last_turns or table.lnr_zero != last_table.lnr_zero
                or table.lnr_step != last_table.lnr_step
                or table.values.shape != last_table.values.shape
                or not np.array_equal(starts[:, :3], last_starts[:, :3])):
            return None
        # The factor of least squares of the tables; each of their four
        # quantities within the tolerance of its largest value: some are
        # rounding about 0, e.g. the derivatives along b of a sphere
        last = last_table.values.ravel()
        s = float(np.dot(table.values.ravel(), last) / np.dot(last, last))
        expected = s * last_table.values
        largest = np.max(np.abs(expected), axis=(0, 1))
        if not (s > 0 and np.all(
                np.abs(table.values - expected)
                <= _SCALE_TOLERANCE * largest) and np.allclose(
                starts[:, 3:], np.sqrt(s) * last_starts[:, 3:],
                rtol=_SCALE_TOLERANCE, atol=0)):
            return None
        return float(np.sqrt(s))


def potential_at(
        driver: Driver,
        dtype: npt.DTypeLike,
        table: PotentialTable,
        points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the potential of a table ((km/s)^2) at points (an array of
    shape (n, 3): x, y, z, arcsec, in the frame of the spheroid), as the
    orbit kernels take it, and the forces there ((km/s)^2 / arcsec; an
    array of shape (n, 3)).
    """
    def device(array: npt.ArrayLike) -> DeviceArray:
        return driver.mem_copy_h2d(np.ascontiguousarray(array, dtype))
    values = driver.mem_alloc_d((len(points),), dtype)
    forces = driver.mem_alloc_d((len(points), 3), dtype)
    driver.native_class('Orbits', dtype).potential(
        device(table.values), device([table.lnr_zero, table.lnr_step]),
        device(points), values, forces)
    return driver.mem_copy_d2h(values), driver.mem_copy_d2h(forces)
