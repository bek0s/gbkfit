"""
The disks made of clouds (see Clouds).
"""

from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, TypeAlias

import astropy.units
import numpy as np
from annotated_types import Gt, Le

from gbkfit.config import Choices, Seed, Serializable, check_options
from gbkfit.driver import Driver
from gbkfit.math.interpolation import Interpolator
from gbkfit.params import ModelEvaluationError, ParamValues
from .. import traits
from ..plan import FieldsLayout
from . import _nodal
from .pressure import PressureSupport


__all__ = [
    'CloudDisk',
    'CloudDiskPlan',
    'Clouds',
    'split_clouds'
]


# The most clouds of a disk: the kernels count them in int32, and each
# pool has at least one more than its share (see split_clouds)
_MAX_CLOUDS = 10**9

# The share of the clouds of a disk that its pools share evenly, the
# rest by their flux (see split_clouds): so that a pool without flux
# where the clouds are split can take light later, at a cost of at most
# 1 / (1 - _EVEN_SHARE) times the least noise
_EVEN_SHARE = 0.1

# How the light of a cloud is deposited on the grid (see Clouds)
CloudDeposit: TypeAlias = Annotated[
    Literal['linear', 'nearest'],
    Choices(linear='Cells around it, by distance', nearest='Nearest cell')]


class Clouds(Serializable):
    """
    The clouds of a disk made of clouds (see Disk): nclouds clouds drawn
    at random from its density, with the random numbers of the given
    seed: a sample of the smooth disk of the same parts, to which it
    converges as its clouds get more. The clouds are drawn in pools.
    The density polar traits that the disk draws as a whole
    (see RPTrait.has_analytical_integral; e.g. the uniform one and the
    mixtures of blobs) have one pool each, which follows them exactly;
    the others have one for each ring (subrings of width rstep), of the
    flux of the trait over it (its integral, see RPTrait.cloud_flux),
    whose clouds are at radii drawn from the trait across it, and at
    azimuths drawn from the trait at their radii. The tail of a trait
    beyond the last ring (see RPTrait.tail_scale) has a pool of its
    own, drawn from it exactly.

    The clouds are split among the pools by their flux, as TiRiFiC
    splits them (in data of even noise, the least noise of the model
    for its number of clouds), with a tenth of them shared evenly, so
    that every pool can take light (see split_clouds); the clouds of a
    pool share its flux. A fit splits them once, at the reference
    values of the parameters (see ParamSpace.reference; e.g. its
    start), and keeps the split: as the flux of a pool changes, its
    clouds stay where they are and their light changes with it, so that
    the model changes continuously, as fits that take derivatives need
    (a count that follows the flux, as that of TiRiFiC does, changes
    the model by whole clouds). Without reference values (e.g. an
    evaluation alone), each evaluation splits them at its own values.

    The light of a cloud is deposited on the grid by linear weights
    along each axis (cloud-in-cell): shared among the 4 pixels around it
    on the sky, and between the 2 planes around it in depth, so that the
    model changes continuously as the clouds move with the parameters:
    fits that take derivatives need it. It blurs the model by a box of
    one cell more than the nearest cell does (a spread of 0.29 cells),
    small next to a PSF of a few pixels. Depth changes the light only
    through opacity (and the 3d extra outputs). Its nearest cell alone
    (as TiRiFiC, BBarolo and KinMS do) is about 2 times faster on a GPU
    and 3 on a CPU, but the model then jumps as a cloud crosses the edge
    of a cell: for fitters that take no derivatives.

    Parameters
    ----------
    nclouds : int
        The number of clouds (about that: each pool has at least one).
    seed : int, optional
        The seed of the random numbers of the clouds, from 0 to
        2^32 - 1.
    deposit : {'linear', 'nearest'}, optional
        How the light of each cloud is deposited on the grid: among the
        cells around it by linear weights along each axis, or all in
        its nearest cell.

    Raises
    ------
    ValueError
        If nclouds is not from 1 to 10^9, or the seed is not from 0 to
        2^32 - 1.
    """

    config_titles = dict(
        nclouds='Number of clouds', seed='Seed', deposit='Deposit')
    config_start = dict(nclouds=1_000_000)

    def dump(self) -> dict[str, Any]:
        return dict(
            nclouds=self._nclouds, seed=self._seed, deposit=self._deposit)

    def __init__(
            self,
            nclouds: Annotated[int, Gt(0), Le(_MAX_CLOUDS)],
            seed: Seed = 0,
            deposit: CloudDeposit = 'linear'
    ):
        # The kernels take an unsigned 32-bit seed, as Seed is: a larger
        # one would fail at the first evaluation, with a TypeError that
        # ends a fit
        check_options(Clouds.__init__, locals())
        self._nclouds = nclouds
        self._seed = seed
        self._deposit = deposit

    def nclouds(self) -> int:
        """Return the number of clouds."""
        return self._nclouds

    def seed(self) -> int:
        """Return the seed of the random numbers of the clouds."""
        return self._seed

    def deposit(self) -> CloudDeposit:
        """Return how the light of each cloud goes on the grid."""
        return self._deposit


class CloudDisk(_nodal.NodalDisk):
    """
    A disk made of clouds (see Clouds; see NodalDisk for the other
    options).
    """

    def __init__(
            self,
            clouds: Clouds,
            loose: bool,
            tilted: bool,
            rnodes: Sequence[float],
            rstep: float,
            interp: type[Interpolator],
            traits_: dict[str, Sequence[traits.Trait]],
            prefixes: dict[str, str | Sequence[str]],
            density_units: dict[str, astropy.units.UnitBase | None],
            opacity_lines: Sequence[int] = (),
            equilibrium: traits.DispersionEquilibrium | None = None,
            height: traits.RHTraitEquilibrium | None = None,
            pressure_support: PressureSupport | None = None,
            fluid: tuple[str, ...] = (),
            systemic: bool = True,
            places: Mapping[str, Sequence[tuple[str | int, ...]]] = {}
    ):
        super().__init__(
            loose, tilted, rnodes, rstep, interp, traits_, prefixes,
            density_units, opacity_lines, equilibrium, height,
            pressure_support, fluid, systemic, places)
        self._clouds = clouds

    def clouds(self) -> Clouds:
        """Return its clouds."""
        return self._clouds

    def plan(
            self,
            driver: Driver,
            nlines: int,
            dtype: np.dtype,
            opacity_rows: Sequence[int] | None = None
    ) -> _nodal.DiskPlan:
        return CloudDiskPlan(self, driver, nlines, dtype, opacity_rows)


def split_clouds(nclouds: int, pool_flux: np.ndarray) -> np.ndarray:
    """
    Return the number of clouds of each pool of a disk of about nclouds
    clouds (see Clouds), of the given (signed) fluxes: by their absolute
    flux, but for a tenth of the clouds, which they share evenly
    (see _EVEN_SHARE); at least one each.
    """
    npools = len(pool_flux)
    share = np.full(npools, 1 / npools)
    total = np.sum(np.abs(pool_flux))
    if total > 0:
        share = ((1 - _EVEN_SHARE) * np.abs(pool_flux) / total
                 + _EVEN_SHARE * share)
    return np.maximum(1, np.round(nclouds * share)).astype(np.int32)


class CloudDiskPlan(_nodal.DiskPlan):
    """
    The evaluation of a CloudDisk, whose clouds are split among its
    pools at each evaluation, or once for all at the reference values of
    its parameters (see lay_out and Clouds).
    """

    def __init__(
            self,
            disk: CloudDisk,
            driver: Driver,
            nlines: int,
            dtype: np.dtype,
            opacity_rows: Sequence[int] | None = None
    ):
        super().__init__(disk, driver, nlines, dtype, opacity_rows)
        # The clouds are made in pools, of each density trait: one for
        # the disk within its last ring with an analytical integral, or
        # else one for each ring (the rings are centred on the subnodes
        # between the first and the last, the centre and the last node),
        # and one for its tail beyond, if it has one. For each pool: the
        # cumulative number of clouds, and the (signed) flux of each of
        # its clouds. Also, for each density trait, whether it has an
        # analytical integral.
        rptraits = disk.traits('rpt')
        analytical = [t.has_analytical_integral() for t in rptraits]
        self._s_has_analytical_integral = driver.mem_alloc_s(
            len(rptraits), bool)
        host, device = self._s_has_analytical_integral
        host[:] = analytical
        driver.mem_copy_h2d(host, device)
        nrings = len(disk.subrnodes()) - 2
        npools = sum(
            (1 if h else nrings) + t.has_tail()
            for h, t in zip(analytical, rptraits))
        self._s_ncloudscsum = driver.mem_alloc_s(npools, np.int32)
        self._s_cloud_flux = driver.mem_alloc_s(npools, dtype)
        # The number of clouds of each pool, once split for all
        # evaluations (see lay_out)
        self._counts: np.ndarray | None = None

    def lay_out(self, params: ParamValues) -> None:
        """
        Split the clouds among the pools by their flux at the reference
        values of the parameters, for all evaluations (see Clouds and
        LaidOut).

        Raises
        ------
        ValueError
            If the flux of the pools is not a finite number there.
        """
        params = self._write_params(
            self._disk.trait_inputs(None) | dict(params))
        try:
            pool_flux = self._pool_flux(params)
        except ModelEvaluationError as e:
            raise ValueError(str(e)) from e
        self._counts = split_clouds(
            self._disk.clouds().nclouds(), pool_flux)

    def fields_layout(self) -> FieldsLayout:
        # j, v, s, its line opacity and the scratch of the moments of
        # the clouds
        nk = self._fields_lines()
        return FieldsLayout(layer=False, nslots=4 + nk, line_opacity=nk > 0)

    def _pool_flux(self, params: ParamValues) -> np.ndarray:
        """
        Return the (signed) flux of each pool: of each trait
        (see RPTrait.cloud_flux), of its parameters by their names in it
        (the node-wise ones at the subnodes).

        Raises
        ------
        ModelEvaluationError
            If it is not a finite number.
        """
        disk = self._disk
        pool_flux = []
        subrnodes = np.asarray(disk.subrnodes(), dtype=float)
        for trait, pnames in zip(
                disk.traits('rpt'), disk.trait_params('rpt').pnames):
            trait_params = {
                name: params[prefixed] for name, prefixed in pnames.items()}
            pool_flux.extend(np.atleast_1d(
                trait.cloud_flux(trait_params, subrnodes)))
        pool_flux = np.asarray(pool_flux, np.float64)
        if not np.all(np.isfinite(pool_flux)):
            raise ModelEvaluationError(
                "the flux of the density traits of the disk of clouds is not "
                "a finite number (e.g. of a profile at a bound of its "
                "parameters)")
        return pool_flux

    def _impl_evaluate(
            self,
            params: ParamValues,
            grid_and_outputs: dict[str, Any],
            out_extra: dict[str, Any] | None
    ) -> None:
        disk = self._disk
        driver = self._driver
        pool_flux = self._pool_flux(params)
        counts = self._counts
        if counts is None:
            counts = split_clouds(disk.clouds().nclouds(), pool_flux)
        # The clouds of each pool share its flux (a negative flux gives
        # negative clouds)
        self._s_ncloudscsum[0][:] = np.cumsum(counts)
        self._s_cloud_flux[0][:] = pool_flux / counts
        for host, device in (self._s_ncloudscsum, self._s_cloud_flux):
            driver.mem_copy_h2d(host, device)

        self._backend.mcdisk_evaluate(
            self._native_disk,
            cloud_flux=self._s_cloud_flux[1],
            seed=disk.clouds().seed(),
            linear=disk.clouds().deposit() == 'linear',
            nclouds=int(counts.sum()),
            ncloudscsum=self._s_ncloudscsum[1],
            has_analytical_integral=self._s_has_analytical_integral[1],
            **grid_and_outputs)
