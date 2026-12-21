"""
The disks made of clouds (see Clouds).
"""

from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, TypeAlias

import astropy.units
import numpy as np
from annotated_types import Gt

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
    'Clouds'
]


# The most clouds the kernels draw: they count them in int32
_MAX_CLOUDS = np.iinfo(np.int32).max

# How the light of a cloud is deposited on the grid (see Clouds)
CloudDeposit: TypeAlias = Annotated[
    Literal['linear', 'nearest'],
    Choices(linear='Cells around it, by distance', nearest='Nearest cell')]


class Clouds(Serializable):
    """
    The clouds of a disk made of clouds (see Disk): drawn at random from
    its density, each of the flux cflux, with the random numbers of the
    given seed: a sample of the smooth disk of the same parts. The
    clouds of the density polar traits that the disk draws as a whole
    (see RPTrait.has_analytical_integral; e.g. the uniform one and the
    mixtures of blobs) follow them exactly; those of the others are
    drawn ring by ring (subrings of width rstep): each ring has the flux
    of the trait over it (its integral, see RPTrait.cloud_flux), and its
    clouds are at radii drawn from the trait across it, and at azimuths
    drawn from the trait at their radii. The tail of a trait beyond the
    last ring (see RPTrait.tail_scale) has its clouds too, drawn from it
    exactly. The last cloud of each ring (or trait) has the rest of its
    flux, so that it fades in or out as the flux changes: the model
    changes continuously with the density. A disk of clouds converges to
    the smooth disk as its clouds get more (smaller cflux).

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
    cflux : float
        The flux (density) of each cloud.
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
        If cflux is not above 0, or the seed is not from 0 to 2^32 - 1.
    """

    config_titles = dict(
        cflux='Flux of a cloud', seed='Seed', deposit='Deposit')
    config_start = dict(cflux=0.001)

    def dump(self) -> dict[str, Any]:
        return dict(
            cflux=self._cflux, seed=self._seed, deposit=self._deposit)

    def __init__(
            self,
            cflux: Annotated[float, Gt(0)],
            seed: Seed = 0,
            deposit: CloudDeposit = 'linear'
    ):
        # The kernels take an unsigned 32-bit seed, as Seed is: a larger
        # one would fail at the first evaluation, with a TypeError that
        # ends a fit
        check_options(Clouds.__init__, locals())
        self._cflux = float(cflux)
        self._seed = seed
        self._deposit = deposit

    def cflux(self) -> float:
        """Return the flux of each cloud."""
        return self._cflux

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


class CloudDiskPlan(_nodal.DiskPlan):
    """The evaluation of a CloudDisk."""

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
        # cumulative number of clouds, the (signed) flux of each of its
        # clouds but the last, and that of its last. Also, for each
        # density trait, whether it has an analytical integral.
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
        self._s_last_cloud_flux = driver.mem_alloc_s(npools, dtype)

    def fields_layout(self) -> FieldsLayout:
        # j, v, s, its line opacity and the scratch of the moments of
        # the clouds
        nk = self._fields_lines()
        return FieldsLayout(layer=False, nslots=4 + nk, line_opacity=nk > 0)

    def _impl_evaluate(
            self,
            params: ParamValues,
            grid_and_outputs: dict[str, Any],
            out_extra: dict[str, Any] | None
    ) -> None:
        disk = self._disk
        driver = self._driver
        # The flux of each pool: of each trait (see RPTrait.cloud_flux),
        # of its parameters by their names in it (the node-wise ones at
        # the subnodes)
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

        # Each pool has as many clouds as its flux needs at cflux each,
        # the last with the rest of its flux (a negative flux gives
        # negative clouds): as the flux changes, its last cloud fades in
        # or out, so that the model changes continuously with it
        cflux = disk.clouds().cflux()
        nclouds = np.ceil(np.abs(pool_flux) / cflux)
        if not np.sum(nclouds) <= _MAX_CLOUDS:
            raise ModelEvaluationError(
                f"the disk of clouds needs {np.sum(nclouds):.3g} clouds of "
                f"flux cflux = {disk.clouds().cflux()}, but the kernels draw "
                f"at most {_MAX_CLOUDS}; give it a larger cflux")
        nclouds = nclouds.astype(np.int32)
        cloud_flux = np.sign(pool_flux) * cflux
        last_cloud_flux = pool_flux - (nclouds - 1) * cloud_flux

        self._s_ncloudscsum[0][:] = np.cumsum(nclouds)
        self._s_cloud_flux[0][:] = cloud_flux
        self._s_last_cloud_flux[0][:] = last_cloud_flux
        for host, device in (
                self._s_ncloudscsum, self._s_cloud_flux,
                self._s_last_cloud_flux):
            driver.mem_copy_h2d(host, device)

        self._backend.mcdisk_evaluate(
            self._native_disk,
            cloud_flux=self._s_cloud_flux[1],
            last_cloud_flux=self._s_last_cloud_flux[1],
            seed=disk.clouds().seed(),
            linear=disk.clouds().deposit() == 'linear',
            nclouds=int(nclouds.sum()),
            ncloudscsum=self._s_ncloudscsum[1],
            has_analytical_integral=self._s_has_analytical_integral[1],
            **grid_and_outputs)
