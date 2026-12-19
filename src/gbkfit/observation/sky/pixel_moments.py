"""
The observation of moments of the spectra on a grid of pixels: moment
maps.
"""

from collections.abc import Mapping
from typing import Any

from gbkfit.config import check_options
from gbkfit.dataset import Data, Dataset, DatasetPixelMoments
from gbkfit.driver import Driver
from gbkfit.grid import (
    Rota, Rpix, Rval, Size, SpectralAxis, Step, grid_options)
from gbkfit.instrument import Instrument
from gbkfit.lensing import SourceGrid
from gbkfit.model import DataUnit, LinesTracer, LosvdTracer
from gbkfit.moments import (
    FluxFloor, Method, MomentOrders, MomentsPlan, check_moment_items,
    check_moment_orders, moment_item, split_moments)
from .._scene import SeenScenes
from ..depth import Depth
from ..noise import Noise
from ..plan import ModelData
from ..weights import Weights
from . import _model_cube, _moments
from ._cube_plan import CubePlan, SkyDrawing
from ._data_units import ItemUnits, LightUnit, data_unit
from ._options import MedianSize, Oversampling2, check_median_size
from .base import DType, ObservationSky, SkyOptions


__all__ = [
    'ObservationPixelMoments'
]


class ObservationPixelMoments(ObservationSky):
    """
    Moments of the spectra on a grid of pixels: moment maps of a
    spectral cube of the model, seen through the instrument. The maps
    are of some orders (0 to 7), as the data items moment0 to moment7,
    but h3 and h4 of the method gauss_hermite
    (see gbkfit.moments.moment_item).

    The moments are measured from a spectral cube with the spatial axes
    of the maps, and a spectral axis (spectral).

    Its options are those below, then those of every observation on the
    sky (see ObservationSky). Data it is made for give those of its grid
    and its orders (given too, they serve only without data); without
    data, size is required.

    Parameters
    ----------
    spectral : SpectralAxis
        The spectral axis of the cube the maps are measured from
        (see SpectralAxis), and the convention of the velocities of the
        maps, as the data were measured, which is required (or its rest;
        see check_convention): none is right for all data (e.g. radio
        for HI, optical for lines of ionised gas, log for the stars of
        pPXF). By default, its channels are of 1 km/s and span
        1000 km/s, centred on 0; with data, its size and rval cover the
        velocities of the data: the range of moment 1, and three times
        the largest dispersion (moment 2, but at least 100 km/s) on each
        side.
    size : int or Sequence of int, optional
        The number of pixels of the maps (nx, ny).
    step, rpix, rval : float or Sequence of float, optional
        The world coordinates of the maps (see Coords); without data, a
        step of 1, rval 0, and rpix the centre by default.
    rota : float, optional
        The rotation of the maps on the sky; 0 by default without data.
    flux_floor : float, optional
        The spectra of the model whose moment 0 is not above this
        fraction of the largest of the maps (in absolute value) have no
        moments (they are masked): 1e-6 by default, from 0 to below 1.
        It keeps out spectra of hardly any flux, whose moments are noise
        (e.g. of the rounding of convolutions); what the data lack is
        for their mask and their likelihood (e.g. upper limits).
    orders : Sequence of int, optional
        The orders of the moments; 0, 1 and 2 by default without data.
    method : str, optional
        How the maps are measured from the spectra, as the maps of the
        data were: 'moments'; 'gauss_fit' (the flux, centre and
        dispersion of a Gaussian fitted to each, for the orders 0 to 2);
        or 'gauss_hermite' (of a Gauss-Hermite series fitted to each,
        for the orders 0 to 4: its flux, centre, dispersion, h3 and h4,
        with the polynomials of van der Marel & Franx 1993, as pPXF).
    median_size : int, optional
        The size (an odd number of pixels, at least 3) of the median
        filter that smoothed the cube on the sky before the maps of the
        data were measured, which smooths the spectra of the model as
        well (e.g. 3, of cubes of KMOS3D): each channel takes the median
        of the square of the size about each pixel, with zero beyond the
        edges (see ModelCube). The median of a sum is not the sum of the
        medians: the channels of the model (the step of spectral) are
        then those of that cube. None by default.

    Raises
    ------
    ValueError
        If the orders are not valid for the method, flux_floor is not
        from 0 to below 1, the convention of the velocities is not
        known, median_size is not an odd number of at least 3, or an
        option of every observation on the sky is not valid
        (see ObservationSky).

    References
    ----------
    Cappellari, M. 2017, MNRAS, 466, 798 (pPXF)
    Cappellari, M., & Emsellem, E. 2004, PASP, 116, 138 (pPXF)
    van der Marel, R. P., & Franx, M. 1993, ApJ, 407, 525
    Wisnioski, E., et al. 2015, ApJ, 799, 209 (KMOS3D)
    """

    dataset_class = DatasetPixelMoments

    spectral_view = True
    orbit_stars = None

    # Moment maps have no spectral axis
    spectral_axis = None

    config_titles = _moments.OPTION_TITLES

    @staticmethod
    def type() -> str:
        return 'pixel_moments'

    @staticmethod
    def type_title() -> str:
        return 'Pixel moments (maps)'

    defaults_without_data = ObservationSky.defaults_without_data | dict(
        orders=(0, 1, 2))

    @classmethod
    def sampling_from_data(cls, dataset: Dataset) -> tuple[str, ...]:
        # The grid and the orders
        return super().sampling_from_data(dataset) + ('orders',)

    @classmethod
    def _options_from_data(
            cls, dataset: DatasetPixelMoments, options: dict[str, Any]
    ) -> dict[str, Any]:
        # The grid and the orders of the maps, and the spectral axis of
        # the cube, if given, which covers the velocities of the data
        # unless its size and rval are given,
        # see _moments.cube_spectral_axis
        return (
            grid_options(dataset.grid()) | dict(orders=dataset.orders())
            | _moments.covered(options.get('spectral'), dataset))

    def _dump_options(
            self, prefix: str, dump_path: bool, overwrite: bool
    ) -> dict[str, Any]:
        return dict(
            spectral=self._spectral.dump(),
            flux_floor=self._flux_floor,
            orders=self._orders,
            method=self._method,
            median_size=self._median_size)

    def _kind_options(self) -> dict[str, Any]:
        return grid_options(self.grid()) | dict(
            spectral=self._spectral, flux_floor=self._flux_floor,
            orders=self._orders, method=self._method,
            median_size=self._median_size)

    def __init__(
            self,
            spectral: SpectralAxis,
            size: Size | None = None,
            step: Step | None = None,
            rpix: Rpix | None = None,
            rval: Rval | None = None,
            rota: Rota | None = None,
            flux_floor: FluxFloor = 1e-6,
            orders: MomentOrders | None = None,
            method: Method = 'moments',
            median_size: MedianSize | None = None,
            source_grid: SourceGrid | None = None,
            instrument: Instrument | None = None,
            tracer: LinesTracer | LosvdTracer | None = None,
            pixel_weights: Weights | None = None,
            flux_scale: str | None = None,
            offsets: Mapping[str, bool] | None = None,
            noise: Noise | None = None,
            oversampling: Oversampling2 = (1, 1),
            depth: Depth | None = None,
            dtype: DType | None = None,
            fft_dtype: DType = 'float64',
            name: str | None = None,
            unit: str | None = None
    ):
        check_options(ObservationPixelMoments.__init__, locals())
        options = self._options(dict(
            size=size, step=step, rpix=rpix, rval=rval, rota=rota,
            spectral=spectral, orders=orders))
        check_median_size(median_size)
        self._median_size = median_size
        self._orders = check_moment_orders(options.pop('orders'), method)
        self._spectral = _moments.cube_spectral_axis(options.pop('spectral'))
        self._flux_floor = flux_floor
        self._method = method
        super().__init__(
            self._make_grid(**options), source_grid, instrument, tracer,
            pixel_weights, flux_scale, offsets, noise, oversampling, depth,
            dtype, fft_dtype, name, unit)

    def _data_pixels_shape(self) -> tuple[int, int]:
        return self._grid.size[1::-1]

    def keys(self) -> tuple[str, ...]:
        return tuple(moment_item(i, self._method) for i in self._orders)

    def make_dataset(self, items: Mapping[str, Data]) -> DatasetPixelMoments:
        return DatasetPixelMoments(
            *split_moments(items), **grid_options(self.grid(), sizes=False),
            footprint=self.footprint())

    def _data_unit(
            self,
            units: ItemUnits | None,
            light: LightUnit | None
    ) -> DataUnit | None:
        return data_unit(
            units, 'moment0' if 0 in self._orders else None,
            abs(self.step()[0] * self.step()[1]), True, light)

    def light_items(self) -> tuple[str, ...]:
        return ('moment0',) if 0 in self._orders else ()

    def model_can_have_missing_values(self) -> bool:
        # Moment 0, the flux, always has a value
        return any(order >= 1 for order in self._orders)

    def orders(self) -> tuple[int, ...]:
        """Return the orders of the moments, sorted."""
        return self._orders

    def flux_floor(self) -> float:
        """
        Return the fraction of the largest moment 0 of the model that
        the moment 0 of a spectrum must be above to have moments.
        """
        return self._flux_floor

    def method(self) -> str:
        """
        Return how the moments are measured
        (see gbkfit.moments.MOMENT_METHODS).
        """
        return self._method

    def spectral(self) -> SpectralAxis:
        """
        Return the spectral axis of the cube the maps are measured from.
        """
        return self._spectral

    def _check_options(self, options: SkyOptions) -> None:
        if options.pixel_weights is not None and self._method != 'moments':
            raise ValueError(
                f"the method {self._method} does not support pixel_weights "
                f"yet")
        _moments.warn_unmasked_noise(self._flux_floor, options.instrument)

    def _check_scenes(self, scenes: SeenScenes) -> None:
        _moments.check_one_line(scenes)
        super()._check_scenes(scenes)

    def check_dataset(self, dataset: Dataset) -> None:
        check_moment_items(dataset, self._method)
        super().check_dataset(dataset)

    def _plan(self, driver: Driver, drawing: SkyDrawing) -> PixelMomentsPlan:
        options = self._sky_options
        model_cube = _moments.spectra_model_cube(
            self, options, self._median_size)
        return PixelMomentsPlan(self, model_cube, driver, drawing, options)


class PixelMomentsPlan(CubePlan):
    """
    The evaluation of an observation of moment maps
    (see ObservationPixelMoments): its cube (see CubePlan), and the
    moments of its spectra, measured as those of the data
    (see MomentsPlan).
    """

    def __init__(
            self,
            observation: ObservationPixelMoments,
            model_cube: _model_cube.ModelCube,
            driver: Driver,
            drawing: SkyDrawing,
            options: SkyOptions
    ):
        super().__init__(model_cube, driver, drawing, options)
        self._moments = MomentsPlan(
            driver, observation.size(), observation.orders(),
            observation.flux_floor(), observation.method(), options.dtype)

    def _measure(self, draw: bool = False) -> ModelData:
        # The moment maps, with the mask and the weight map they share:
        # of the model, or of a mock draw (data, see _measure_draw)
        plan = self._model_cube_plan
        grid = self._model_cube.grid()
        measure = self._moments.measure if draw else self._moments.evaluate
        return _moments.model_data(measure(
            grid.coords.step, grid.zero(), plan.cube(), plan.weights()))

    def _measure_draw(self) -> ModelData:
        return self._measure(draw=True)
