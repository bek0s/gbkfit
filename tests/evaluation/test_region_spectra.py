"""
Tests for spectra in regions of the sky (aspec): the sums of a spectral
cube in regions (apertures or bins), which must match those of an scube.
"""

import copy

import gbkfit.dataset
from gbkfit.grid import Coords, SpectralAxis, make_grid
from gbkfit.io import write_data
import gbkfit.params
import numpy as np
import pytest
from astropy.io import fits
from modelutils import group_plan

from gbkfit.dataset import (
    Data, DatasetRegionSpectra, RegionsApertures, RegionsBins)


GALAXY = dict(components=[dict(
    type='line_thin_disk', loose=False, tilted=False,
    rnodes=list(range(0, 14)),
    rptraits=dict(type='exponential'),
    vptraits=dict(type='arctan', direction='tan'),
    dptraits=dict(type='uniform'))])

PROPERTIES = dict(
    vsys=0, xpos=0.3, ypos=-0.6, posa=50, incl=60,
    rpt_a=1, rpt_s=4, vpt_rt=2, vpt_vt=150, dpt_a=20)


INSTRUMENT = dict(
    psf=dict(type='gauss', sigma=1.5),
    lsf=dict(type='gauss', sigma='15 km/s'))

SCUBE = dict(
    type='pixel_spectra', size=[32, 41], step=[1, 1],
    spectral=dict(size=51, step=10, convention='relativistic'), **INSTRUMENT)

APERTURES = [
    dict(type='circle', x=2, y=-3, radius=2.5),
    dict(type='rectangle', x=-1, y=1, length=12, width=1, posa=50),
    dict(type='field')]


def evaluate(driver, observable):
    plan = group_plan([
        dict(driver=dict(type=driver.type()), galaxy=GALAXY,
             observation=copy.deepcopy(observable))])
    params = gbkfit.params.ParamSpace.from_properties(
        plan.group().pdescs(), PROPERTIES)
    data = plan.model_h(params.evaluate())[0]
    return next(iter(data.values())).data


def aspec_of_apertures(apertures):
    return dict(
        type='region_spectra',
        regions=dict(type='apertures', apertures=apertures), size=[32, 41],
        step=[1, 1],
        spectral=dict(size=51, step=10, convention='relativistic'),
        **INSTRUMENT)


def observation_of(case, **options):
    """
    The observation of a case of the tests, without its instrument, with
    the given options (e.g. its data), on the spatial grid of the case.
    """
    from gbkfit.observation import (
        ObservationRegionSpectra, observation_parser)
    seen = observation_parser.load(
        {k: v for k, v in copy.deepcopy(case).items()
         if k not in INSTRUMENT})
    return ObservationRegionSpectra(
        regions=seen.regions(), spectral=seen.spectral(),
        size=case['size'], step=case['step'], **options)


def test_region_spectra_of_apertures_are_the_sums_of_pixel_spectra(driver):
    # The cube of region_spectra is that of pixel_spectra, so its
    # spectra are the sums of its pixels weighted by the overlaps of the
    # apertures (and the area of a pixel, 1 here)
    scube = evaluate(driver, SCUBE)
    aspec = evaluate(driver, aspec_of_apertures(APERTURES))
    assert aspec.shape == (51, 3)
    grid = make_grid((32, 41))
    weights = gbkfit.dataset.regions_parser.load(
        dict(type='apertures', apertures=APERTURES)).weights(grid)
    expected = (weights @ scube.reshape(51, -1).T).T
    np.testing.assert_allclose(aspec, expected, rtol=1e-5, atol=1e-6)
    # The field is the whole cube: the integrated spectrum
    np.testing.assert_allclose(
        aspec[:, 2], scube.sum(axis=(1, 2)), rtol=1e-5)


def test_region_spectra_of_bins_are_the_sums_of_pixel_spectra(driver):
    # Bins on the grid of pixel_spectra: the cube of region_spectra is
    # on their grid
    index = np.full((41, 32), -1)
    index[10:20, 5:15] = 0
    index[20:30, 10:25] = 1
    index[5, 5] = 2
    scube = evaluate(driver, SCUBE)
    observable = dict(
        type='region_spectra',
        spectral=dict(size=51, step=10, convention='relativistic'),
        **INSTRUMENT, regions=dict(type='bins', file='bins.fits'))
    write_data('bins.fits', index, Coords(
        (1, 1), (15.5, 20), (0, 0), 0))
    aspec = evaluate(driver, observable)
    expected = np.stack(
        [scube[:, index == i].sum(axis=1) for i in range(3)], axis=1)
    np.testing.assert_allclose(aspec, expected, rtol=1e-5, atol=1e-6)


def test_region_spectra_of_bins_sum_their_valid_pixels(driver):
    # Bins whose pixels are valid in some channels only (e.g. of a cube
    # of data with masked voxels): each channel of a spectrum of the
    # model is the sum of the pixels valid there; the bins dump and load
    # them
    index = np.full((41, 32), -1)
    index[10:20, 5:15] = 0
    index[20:30, 10:25] = 1
    valid = np.ones((51, 41, 32), np.uint8)
    valid[20:30, 12, 5:10] = 0
    valid[:, 25, 20] = 0
    scube = evaluate(driver, SCUBE)
    write_data('bins.fits', index, Coords(
        (1, 1), (15.5, 20), (0, 0), 0))
    fits.writeto('valid.fits', valid, overwrite=True)
    observable = dict(
        type='region_spectra',
        spectral=dict(size=51, step=10, convention='relativistic'),
        **INSTRUMENT,
        regions=dict(type='bins', file='bins.fits', valid='valid.fits'))
    aspec = evaluate(driver, observable)
    expected = np.stack(
        [(scube * valid)[:, index == i].sum(axis=1) for i in range(2)],
        axis=1)
    np.testing.assert_allclose(aspec, expected, rtol=1e-5, atol=1e-6)
    regions = gbkfit.dataset.regions_parser.load(observable['regions'])
    info = gbkfit.dataset.regions_parser.dump(regions, prefix='copy_')
    assert gbkfit.dataset.regions_parser.load(info) == regions


@pytest.mark.parametrize('step', [1.0, 0.5])
def test_region_spectra_of_a_point_is_its_flux(driver, step):
    # The spectra of regions are fluxes: around a point, its flux,
    # whatever the size of the pixels of the model
    galaxy = dict(components=[
        dict(type='line_point', kinematics=dict(type='gauss'))])
    observable = dict(
        type='region_spectra', size=[int(16 / step)] * 2, step=[step, step],
        spectral=dict(size=51, step=10, convention='relativistic'),
        regions=dict(type='apertures', apertures=[
            dict(type='circle', x=0, y=0, radius=3)]))
    plan = group_plan([dict(
        driver=dict(type=driver.type()), galaxy=galaxy,
        observation=observable)])
    params = gbkfit.params.ParamSpace.from_properties(
        plan.group().pdescs(), dict(xpos=0, ypos=0, flux=2, vsys=0, disp=30))
    spectrum = plan.model_h(params.evaluate())[0]['spectra'].data[:, 0]
    assert spectrum.sum() * 10 == pytest.approx(2, rel=1e-4)


def test_region_spectra_objective_residual(driver):
    # Data equal to the model plus 1, with errors of 2: every residual
    # (model - data) / error is -0.5
    from gbkfit.model import galaxy_parser
    from gbkfit.objective import Likelihoods, Objective
    from gbkfit.instrument import Instrument, instrument_parser
    from gbkfit.observation import ObservationGroup
    case = aspec_of_apertures(APERTURES[:2])
    model = evaluate(driver, case)
    dataset = DatasetRegionSpectra(
        Data(model + 1, error=np.full_like(model, 2)),
        observation_of(case).regions(),
        spectral=SpectralAxis(step=10, convention='relativistic'))
    observation = observation_of(
        case, instrument=Instrument()).for_data(dataset)
    group = ObservationGroup(
        [galaxy_parser.load(copy.deepcopy(GALAXY))], [observation])
    params = gbkfit.params.ParamSpace.from_properties(
        group.pdescs(), PROPERTIES)
    residual = Objective(
        group.plan(driver), Likelihoods(group, [dataset])
    ).residual_nddata_h(params.evaluate())
    # Without the instrument, the model differs from the data
    assert not np.allclose(residual[0]['spectra'], -0.5)
    observation = observation_of(
        case, instrument=instrument_parser.load(copy.deepcopy(INSTRUMENT))
    ).for_data(dataset)
    group = ObservationGroup(
        [galaxy_parser.load(copy.deepcopy(GALAXY))], [observation])
    residual = Objective(
        group.plan(driver), Likelihoods(group, [dataset])
    ).residual_nddata_h(params.evaluate())
    np.testing.assert_allclose(residual[0]['spectra'], -0.5, rtol=1e-5)


def test_region_spectra_data_round_trip(tmp_path):
    # The spectra are written with the regions along x and the velocity
    # along y, and read back with the world coordinates of the velocity
    from gbkfit.dataset import dataset_parser
    regions = RegionsApertures([
        gbkfit.dataset.aperture_parser.load(info) for info in APERTURES])
    dataset = DatasetRegionSpectra(
        Data(np.arange(51 * 3.0).reshape(51, 3)), regions,
        spectral=SpectralAxis(
            step=10, rpix=4, rval=1500, convention='relativistic'))
    info = dataset_parser.dump(dataset, prefix=str(tmp_path / ''))
    info.pop('spectral')
    loaded = dataset_parser.load(info)
    assert loaded.regions() == regions
    assert loaded.spectral_grid().size == (51,)
    np.testing.assert_allclose(loaded.spectral_grid().coords.step, [10])
    np.testing.assert_allclose(loaded.spectral_grid().coords.rpix, [4])
    np.testing.assert_allclose(loaded.spectral_grid().coords.rval, [1500])
    np.testing.assert_array_equal(
        loaded['spectra'].data(), dataset['spectra'].data())


def test_the_spectra_of_one_region_are_read_and_dumped(tmp_path):
    # e.g. a global HI profile: the axis of the one region, of length 1,
    # is the data's own (an axis of Stokes I is not), in a file and in a
    # dump read back
    from gbkfit.dataset import dataset_parser
    regions = dict(type='apertures', apertures=APERTURES[:1])
    spectrum = np.exp(-0.5 * ((np.arange(20) - 10) / 3) ** 2)
    fits.writeto(tmp_path / 'global.fits', spectrum.reshape(1, 20, 1),
                 fits.Header(dict(
                     CTYPE2='VRAD', CUNIT2='km/s', CDELT2=10.0, CRPIX2=1.0,
                     CRVAL2=500.0, CTYPE3='STOKES', CRVAL3=1.0)))
    dataset = dataset_parser.load(dict(
        type='region_spectra', data=str(tmp_path / 'global.fits'),
        error=0.01, regions=regions))
    assert dataset['spectra'].shape() == (20, 1)
    np.testing.assert_allclose(dataset['spectra'].data()[:, 0], spectrum)
    np.testing.assert_allclose(dataset.spectral_grid().coords.rval, [500])
    loaded = dataset_parser.load(
        dataset_parser.dump(dataset, prefix=str(tmp_path / 'dump_')))
    np.testing.assert_array_equal(
        loaded['spectra'].data(), dataset['spectra'].data())


def test_the_correlations_of_region_spectra_are_dumped_by_name(tmp_path):
    # The file of the correlation of the noise of the spectra (e.g. of
    # a measured LSF) is named after the dataset, next to it
    import astropy.units as u
    from gbkfit.instrument import LSFProfile
    regions = RegionsApertures([
        gbkfit.dataset.aperture_parser.load(info) for info in APERTURES])
    profile = LSFProfile(
        np.array([0.25, 0.5, 1, 0.5, 0.25]), 10 * u.km / u.s)
    dataset = DatasetRegionSpectra(
        Data(np.ones((51, 3)), spectral_correlation=profile), regions,
        spectral=SpectralAxis(
            step=10, rpix=4, rval=1500, convention='relativistic'))
    info = dataset.dump(prefix=str(tmp_path / 'data_'))
    assert info['spectral_correlation']['file'] == str(
        tmp_path / 'data_spectra_spectral_correlation_lsf.fits')


def test_region_spectra_options_replace_the_spectral_axis_of_files(tmp_path):
    from gbkfit.dataset import dataset_parser
    regions = RegionsApertures([
        gbkfit.dataset.aperture_parser.load(info) for info in APERTURES])
    dataset = DatasetRegionSpectra(
        Data(np.ones((51, 3))), regions,
        spectral=SpectralAxis(
            step=10, rpix=4, rval=1500, convention='relativistic'))
    info = dataset_parser.dump(dataset, prefix=str(tmp_path / ''))
    coords = dataset_parser.load(
        info | dict(spectral=dict(step=5, rpix=6))).spectral_grid().coords
    np.testing.assert_allclose(coords.step, [5])
    np.testing.assert_allclose(coords.rpix, [6])
    # The velocity of the header at the channel rpix
    np.testing.assert_allclose(coords.rval, [1520])


def test_region_spectra_observation_from_data(tmp_path):
    # The regions and the spectral axis come from the data; the spatial
    # grid of apertures is given
    from gbkfit.observation import observation_parser
    regions = RegionsApertures([
        gbkfit.dataset.aperture_parser.load(info) for info in APERTURES])
    dataset = DatasetRegionSpectra(
        Data(np.ones((51, 3))), regions,
        spectral=SpectralAxis(step=10, rval=1500, convention='relativistic'))
    data_info = dataset.dump(prefix=str(tmp_path / ''))
    loaded = gbkfit.dataset.dataset_parser.load(data_info)
    info = dict(type='region_spectra', size=[32, 41])
    observation = observation_parser.load(
        copy.deepcopy(info), dataset=loaded)
    assert observation.size() == (32, 41, 51)
    assert observation.spectral_grid() == dataset.spectral_grid()
    assert observation.regions() == regions
    # A dump of the observation does not repeat what the data give
    dumped = observation_parser.dump(
        observation, prefix=str(tmp_path / 'dump_'))
    assert {'size', 'step', 'rpix', 'rval', 'rota'} <= set(dumped)
    assert not {'regions', 'spectral'} & set(dumped)
    # Given too, they serve only without data
    assert observation_parser.load(
        info | dict(spectral=dict(step=10)), dataset=loaded
    ).spectral_grid() == dataset.spectral_grid()


def test_other_region_spectra_give_their_spectral_axis():
    # A copy with other data, e.g. mock data, is the same observation;
    # the data win: their spectral axis is that of the copy
    case = aspec_of_apertures(APERTURES)
    dataset = DatasetRegionSpectra(
        Data(np.ones((51, 3))), observation_of(case).regions(),
        spectral=SpectralAxis(step=5, convention='relativistic'))
    copied = observation_of(case).for_data(dataset)
    assert copied.spectral_grid() == dataset.spectral_grid()


@pytest.mark.parametrize('kind', ['apertures', 'bins'])
def test_region_spectra_observation_of_data_on_a_rotated_grid(kind):
    # The spectral axis of a rotated spatial grid is not rotated: it
    # matches that of the spectra
    from gbkfit.dataset import aperture_parser
    from gbkfit.observation import ObservationRegionSpectra
    spectral = SpectralAxis(size=5, step=10, convention='relativistic')
    if kind == 'apertures':
        regions = RegionsApertures([aperture_parser.load(dict(type='field'))])
        grid = dict(size=[8, 8], rota=30)
    else:
        regions = RegionsBins(np.zeros((4, 4)), rota=20)
        grid = {}
    dataset = DatasetRegionSpectra(
        Data(np.ones((5, 1))), regions,
        spectral=SpectralAxis(step=10, convention='relativistic'))
    ObservationRegionSpectra.from_data(
        dataset, regions=regions, spectral=spectral, **grid)


def test_region_spectra_spatial_grid_options():
    from gbkfit.observation import ObservationRegionSpectra
    bins = RegionsBins(np.zeros((4, 4)))
    with pytest.raises(ValueError, match="remove the options \\['step'\\]"):
        ObservationRegionSpectra(
            regions=bins,
            spectral=SpectralAxis(size=5, convention='relativistic'),
            step=[1, 1])
    apertures = RegionsApertures([
        gbkfit.dataset.aperture_parser.load(dict(type='field'))])
    with pytest.raises(ValueError, match="size of the grid"):
        ObservationRegionSpectra(
            regions=apertures,
            spectral=SpectralAxis(size=5, convention='relativistic'))
    circle = RegionsApertures([gbkfit.dataset.aperture_parser.load(
        dict(type='circle', x=0, y=0, radius=5))])
    with pytest.raises(RuntimeError, match="not inside the grid"):
        ObservationRegionSpectra(
            regions=circle,
            spectral=SpectralAxis(size=5, convention='relativistic'),
            size=[8, 8])


def test_a_unit_per_beam_is_refused_where_it_is_given():
    # The spectra of regions are fluxes: the option unit says so, not
    # the plan of the observation
    from gbkfit.config import error_location
    from gbkfit.observation import observation_parser
    info = {
        k: v for k, v in aspec_of_apertures(APERTURES[:2]).items()
        if k not in INSTRUMENT}
    with pytest.raises(ValueError) as error:
        observation_parser.load(
            info | dict(instrument=INSTRUMENT, unit='Jy/beam'))
    assert error_location(error.value)[0] == ['unit']
    assert 'are fluxes' in str(error.value)
