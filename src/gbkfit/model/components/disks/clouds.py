"""
The disks made of clouds (see Clouds).
"""

import abc
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, TypeAlias

import numpy as np
from annotated_types import Gt, Le

from gbkfit.config import (
    Choices, Seed, TypedParser, TypedSerializable, check_options)
from gbkfit.driver import DeviceArray, Driver
from gbkfit.math.interpolation import Interpolator
from gbkfit.params import ModelEvaluationError, ParamValues
from ...geometries import Turn
from .. import traits
from .._nodal import tail_edge
from ..peaks import Peak
from ..plan import NativeGrid
from . import _nodal
from .pressure import PressureSupport


__all__ = [
    'CloudDisk',
    'CloudDiskPlan',
    'Clouds',
    'CloudsFixedCount',
    'CloudsFixedFlux',
    'clouds_parser',
    'fixed_counts'
]


# The most clouds the kernels draw: they count them in int32
_MAX_DRAWN = np.iinfo(np.int32).max

# The most clouds of each density trait of a fixed number: the most
# density traits (16, MAX_TRAITS) then draw at most 1.6e9 clouds, and
# a few more of the rounding of each pool (see fixed_counts), fewer
# than the kernels can
_MAX_CLOUDS = 10**8

# How the random numbers of the clouds are drawn (see Clouds)
CloudSampling: TypeAlias = Annotated[
    Literal['quasi', 'random'],
    Choices(quasi='Quasi-random (evenly spread)', random='At random')]

# How the light of a cloud is deposited on the grid (see Clouds)
CloudDeposit: TypeAlias = Annotated[
    Literal['linear', 'nearest'],
    Choices(linear='Cells around it, by distance', nearest='Nearest cell')]


class Clouds(TypedSerializable, abc.ABC):
    """
    The clouds of a disk made of clouds (see Disk): drawn from its
    density, with the random numbers of the given seed: a sample of the
    smooth disk of the same parts, to which it converges as its clouds
    get more. The clouds are drawn in pools. The density polar traits
    that the disk draws as a whole (see RPTrait.has_analytical_integral;
    e.g. the uniform one and the mixtures of blobs) have one pool each,
    which follows them exactly; the others have one for each ring
    (subrings of width rstep), of the flux of the trait over it (its
    integral, see RPTrait.cloud_flux), whose clouds are at radii drawn
    from the trait across it, and at azimuths drawn from the trait at
    their radii. The tail of a trait beyond the last ring
    (see RPTrait.tail_scale) has a pool of its own, drawn from it
    exactly.

    The number of clouds of each pool is that of its type: a fixed
    number for each density trait, shared evenly by its pools
    (CloudsFixedCount), or one for each cflux of flux, counted at each
    evaluation, as in TiRiFiC (CloudsFixedFlux). The clouds of a pool
    share its flux (a negative flux gives negative clouds). Each cloud
    draws from a stream of random numbers of its own, of its index in
    its pool and the pool: a change of the number of clouds of a pool
    leaves those of the other pools as they are, and its own others.

    The clouds are quasi-random by default: the first 4 random numbers
    of each (e.g. those of its radius, azimuth and height) are the
    coordinates of a point of a low-discrepancy sequence (the R_4 of
    Roberts 2018), shifted at random for each pool by the seed: the
    clouds of a pool (the first n of it, for any n) spread over it more
    evenly than at random, and the model has far less noise for its
    number of clouds (in tests on a cube, 30 to 600 times less chi^2 of
    noise). Random clouds, as other codes draw them, have a noise that
    falls as 1 / sqrt(n).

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
    seed : int, optional
        The seed of the random numbers of the clouds, from 0 to
        2^32 - 1.
    sampling : {'quasi', 'random'}, optional
        How the clouds are drawn: quasi-random, or at random.
    deposit : {'linear', 'nearest'}, optional
        How the light of each cloud is deposited on the grid: among the
        cells around it by linear weights along each axis, or all in
        its nearest cell.

    References
    ----------
    Roberts, M. 2018, The unreasonable effectiveness of quasirandom
    sequences (extremelearning.com.au)
    """

    config_titles = dict(seed='Seed', sampling='Sampling', deposit='Deposit')

    def dump(self) -> dict[str, Any]:
        return dict(
            seed=self._seed, sampling=self._sampling, deposit=self._deposit)

    def __init__(
            self,
            seed: Seed,
            sampling: CloudSampling,
            deposit: CloudDeposit
    ):
        self._seed = seed
        self._sampling = sampling
        self._deposit = deposit

    def seed(self) -> int:
        """Return the seed of the random numbers of the clouds."""
        return self._seed

    def sampling(self) -> CloudSampling:
        """Return how the clouds are drawn."""
        return self._sampling

    def deposit(self) -> CloudDeposit:
        """Return how the light of each cloud goes on the grid."""
        return self._deposit

    @abc.abstractmethod
    def counts_flux(self) -> bool:
        """
        Check whether the number of clouds of a pool follows its flux.
        """

    @abc.abstractmethod
    def counts(
            self, pool_flux: np.ndarray, trait_pools: Sequence[int]
    ) -> np.ndarray:
        """
        Return the number of clouds of each pool, of the given (signed)
        fluxes.

        Parameters
        ----------
        pool_flux : numpy.ndarray
            The flux of each pool.
        trait_pools : sequence of int
            The number of pools of each density trait, whose pools
            follow each other in pool_flux.

        Returns
        -------
        numpy.ndarray
            The numbers, as int32.

        Raises
        ------
        ModelEvaluationError
            If the kernels cannot draw so many clouds.
        """

    @abc.abstractmethod
    def cloud_flux(
            self, pool_flux: np.ndarray, counts: np.ndarray
    ) -> np.ndarray:
        """
        Return the (signed) flux of each cloud of each pool but its
        last (which has the rest of the flux of the pool), of the given
        fluxes and numbers of clouds (see counts).
        """


class CloudsFixedCount(Clouds):
    """
    A fixed number of clouds for each density trait: their light changes
    with the parameters, not their number, as fits that take derivatives
    need. The number (nclouds, or about that: each pool has at least
    one) is shared evenly by the pools of the trait (see fixed_counts),
    for all evaluations: as the flux of a pool changes, its clouds stay
    where they are, so that the model changes continuously, and in
    proportion to the light of each ring. The counts depend on the rings
    alone, not on the values of the parameters (as those of BBarolo's
    CMODE 0, by the area of each ring). The clouds of a pool share its
    flux equally.

    A faint pool has as many clouds as a bright one, so the model has
    more noise for its number of clouds than if it had them by flux (as
    CloudsFixedFlux has), most where rings or traits differ much in
    brightness: more clouds bring it down. See Clouds for the other
    options.

    Parameters
    ----------
    nclouds : int
        The number of clouds of each density trait. In tests on a cube,
        the chi^2 of 10^5 clouds was within 0.04% of that of 10^6, that
        of 10^4 0.4% off and that of 10^3 5% off.

    Raises
    ------
    ValueError
        If nclouds is not from 1 to 10^8, or the seed is not from 0 to
        2^32 - 1.
    """

    config_titles = dict(nclouds='Clouds of each density trait')
    config_start = dict(nclouds=1_000_000)

    @staticmethod
    def type() -> str:
        return 'fixed_count'

    @staticmethod
    def type_title() -> str:
        return 'Fixed number of clouds'

    def dump(self) -> dict[str, Any]:
        return dict(nclouds=self._nclouds) | super().dump()

    def __init__(
            self,
            nclouds: Annotated[int, Gt(0), Le(_MAX_CLOUDS)],
            seed: Seed = 0,
            sampling: CloudSampling = 'quasi',
            deposit: CloudDeposit = 'linear'
    ):
        # The kernels take an unsigned 32-bit seed, as Seed is: a larger
        # one would fail at the first evaluation, with a TypeError that
        # ends a fit
        check_options(CloudsFixedCount.__init__, locals())
        super().__init__(seed, sampling, deposit)
        self._nclouds = nclouds

    def nclouds(self) -> int:
        """Return the number of clouds of each density trait."""
        return self._nclouds

    def counts_flux(self) -> bool:
        return False

    def counts(
            self, pool_flux: np.ndarray, trait_pools: Sequence[int]
    ) -> np.ndarray:
        return fixed_counts(self._nclouds, trait_pools)

    def cloud_flux(
            self, pool_flux: np.ndarray, counts: np.ndarray
    ) -> np.ndarray:
        return pool_flux / counts


class CloudsFixedFlux(Clouds):
    """
    Clouds of the flux cflux each, as in TiRiFiC: each pool has as many
    as its flux needs, counted at each evaluation, the last with the
    rest of its flux, so that it fades in or out as the flux changes.
    The model then changes continuously with the flux of a pool, but by
    another cloud as its number changes (its slope jumps): for models
    alone, whose noise is the least for their number of clouds (in data
    of even noise), and for fitters that take no derivatives; those that
    take them (e.g. least squares) stop before the best fit.
    See Clouds for the other options.

    Parameters
    ----------
    cflux : float
        The flux (density) of each cloud.

    Raises
    ------
    ValueError
        If cflux is not above 0, or the seed is not from 0 to 2^32 - 1.
    """

    config_titles = dict(cflux='Flux of a cloud')
    config_start = dict(cflux=0.001)

    @staticmethod
    def type() -> str:
        return 'fixed_flux'

    @staticmethod
    def type_title() -> str:
        return 'Fixed flux per cloud'

    def dump(self) -> dict[str, Any]:
        return dict(cflux=self._cflux) | super().dump()

    def __init__(
            self,
            cflux: Annotated[float, Gt(0)],
            seed: Seed = 0,
            sampling: CloudSampling = 'quasi',
            deposit: CloudDeposit = 'linear'
    ):
        check_options(CloudsFixedFlux.__init__, locals())
        super().__init__(seed, sampling, deposit)
        self._cflux = float(cflux)

    def cflux(self) -> float:
        """Return the flux of each cloud."""
        return self._cflux

    def counts_flux(self) -> bool:
        return True

    def counts(
            self, pool_flux: np.ndarray, trait_pools: Sequence[int]
    ) -> np.ndarray:
        cflux = self._cflux
        counts = np.ceil(np.abs(pool_flux) / cflux)
        if not np.sum(counts) <= _MAX_DRAWN:
            # Each pool takes at most one cloud more than its flux over
            # cflux
            flux = np.sum(np.abs(pool_flux))
            smallest = flux / (_MAX_DRAWN - len(pool_flux))
            raise ModelEvaluationError(
                f"the disk of clouds of flux {flux:.3g} needs "
                f"{np.sum(counts):.3g} clouds of cflux {cflux:.3g}; the "
                f"kernels draw at most {_MAX_DRAWN}: give it a cflux of at "
                f"least {smallest:.3g} (e.g. {flux / 1e6:.3g} for a million "
                f"clouds)")
        return counts.astype(np.int32)

    def cloud_flux(
            self, pool_flux: np.ndarray, counts: np.ndarray
    ) -> np.ndarray:
        return np.sign(pool_flux) * self._cflux


clouds_parser = TypedParser(
    Clouds, [CloudsFixedCount, CloudsFixedFlux], family='clouds',
    family_title='Clouds')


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
            amplitudes: dict[str, traits.Amplitude],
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
            amplitudes, opacity_lines, equilibrium, height,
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
            opacity_rows: Sequence[int] | None = None,
            turn: Turn | None = None
    ) -> _nodal.DiskPlan:
        return CloudDiskPlan(
            self, driver, nlines, dtype, opacity_rows, turn)


def fixed_counts(nclouds: int, trait_pools: Sequence[int]) -> np.ndarray:
    """
    Return the number of clouds of each pool of a disk of nclouds
    clouds for each density trait (see CloudsFixedCount), whose pools
    are those of each trait in turn, trait_pools of each: shared evenly
    by the pools of each trait, at least one each.
    """
    return np.concatenate([
        np.full(n, max(1, round(nclouds / n))) for n in trait_pools
    ]).astype(np.int32)


class CloudDiskPlan(_nodal.DiskPlan):
    """The evaluation of a CloudDisk (see Clouds)."""

    def __init__(
            self,
            disk: CloudDisk,
            driver: Driver,
            nlines: int,
            dtype: np.dtype,
            opacity_rows: Sequence[int] | None = None,
            turn: Turn | None = None
    ):
        super().__init__(disk, driver, nlines, dtype, opacity_rows, turn)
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
        self._trait_pools = [
            (1 if h else nrings) + t.has_tail()
            for h, t in zip(analytical, rptraits)]
        npools = sum(self._trait_pools)
        self._s_ncloudscsum = driver.mem_alloc_s(npools, np.int32)
        self._s_cloud_flux = driver.mem_alloc_s(npools, dtype)
        self._s_last_cloud_flux = driver.mem_alloc_s(npools, dtype)
        # The clouds add up in fixed point, so that an evaluation gives
        # the same bits every time (see core/fixed_sums.hpp):
        # the words of the sums of each output, by its name and shape
        # (made at its first evaluation, and left at 0 by each), and
        # the flag of a term out of their range
        self._sums: dict[tuple[str, tuple[int, ...]], Any] = {}
        self._sums_bad = driver.mem_alloc_d(1, np.int32)
        driver.mem_fill(self._sums_bad, 0)

    def samples_points(self) -> bool:
        # Its clouds add their light to the pixels that they are in
        return False

    def peaks(self, params: ParamValues, grid: NativeGrid) -> Sequence[Peak]:
        return ()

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
        edge = tail_edge(disk.rnodes())
        for trait, pnames in zip(
                disk.traits('rpt'), disk.trait_params('rpt').pnames):
            trait_params = {
                name: params[prefixed] for name, prefixed in pnames.items()}
            pool_flux.extend(np.atleast_1d(
                trait.cloud_flux(trait_params, subrnodes, edge)))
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
            grid: Any,
            outputs: Any
    ) -> None:
        clouds = self._disk.clouds()
        driver = self._driver
        pool_flux = self._pool_flux(params)
        counts = clouds.counts(pool_flux, self._trait_pools)
        # The clouds of each pool share its flux, the last the rest of
        # it (a negative flux gives negative clouds)
        cloud_flux = clouds.cloud_flux(pool_flux, counts)
        self._s_ncloudscsum[0][:] = np.cumsum(counts)
        self._s_cloud_flux[0][:] = cloud_flux
        self._s_last_cloud_flux[0][:] = pool_flux - (counts - 1) * cloud_flux
        for host, device in (
                self._s_ncloudscsum, self._s_cloud_flux,
                self._s_last_cloud_flux):
            driver.mem_copy_h2d(host, device)
        # The bounds of the sums: the absolute flux of all the clouds,
        # and that of the lines they add to a spectral cube (the plan's
        # own)
        light = np.sum(np.where(
            counts > 0,
            np.abs(self._s_cloud_flux[0]) * np.maximum(counts - 1, 0)
            + np.abs(self._s_last_cloud_flux[0]), 0))
        line_flux = np.sum(np.abs(self._lines_h[:, 2]))
        self._backend.cloud_disk_evaluate(
            self._native_disk, grid, outputs,
            cloud_flux=self._s_cloud_flux[1],
            last_cloud_flux=self._s_last_cloud_flux[1],
            seed=clouds.seed(),
            quasi=clouds.sampling() == 'quasi',
            linear=clouds.deposit() == 'linear',
            nclouds=int(counts.sum()),
            ncloudscsum=self._s_ncloudscsum[1],
            has_analytical_integral=self._s_has_analytical_integral[1],
            sums=self._sums_of(outputs),
            sums_bad=self._sums_bad,
            light=float(light),
            line_flux=float(line_flux))

    def _sums_of(self, outputs: Any) -> dict[str, DeviceArray]:
        """
        Return the words of the sums in fixed point of the native
        outputs (see cloud_disk_evaluate), by their names: a
        row for each value of the output (of the fields with a slot
        more, of the absolute light of the clouds), of two words for
        float64 and the outputs of light weighted by velocity,
        dispersion or line opacity, else one.
        """
        weighted = ('vdata_cmp', 'ddata_cmp', 'vvec_cmp', 'fields')
        sums = {}
        for name, size in outputs.sizes().items():
            if name == 'fields':
                nslots = 3 + self._fields_lines()
                size = size // nslots * (nslots + 1)
            two = name in weighted or self._dtype == np.float64
            shape = (size, 2 if two else 1)
            words = self._sums.get((name, shape))
            if words is None:
                words = self._driver.mem_alloc_d(shape, np.uint64)
                self._driver.mem_fill(words, 0)
                self._sums[name, shape] = words
            sums[name] = words
        return sums
