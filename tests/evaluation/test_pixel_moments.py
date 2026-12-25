"""
Tests for the moment maps data model (mmaps).
"""

import pathlib

import numpy as np
import pytest

from gbkfit.grid import SpectralAxis


REFERENCE_DIR = pathlib.Path(__file__).parents[1] / 'data' / 'reference_models'


def moments_from_scube(scube, spec_step):
    """
    Moment 1 and 2 maps of a spectral cube whose central channel is at
    velocity zero. Also return the total intensity of every spaxel.
    """
    channels = np.arange(scube.shape[0]) - (scube.shape[0] - 1) / 2
    velocities = channels * spec_step
    intensity = scube.sum(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        moment1 = np.tensordot(velocities, scube, axes=1) / intensity
        moment2 = np.sqrt(
            np.tensordot(velocities ** 2, scube, axes=1) / intensity
            - moment1 ** 2)
    return moment1, moment2, intensity


def test_pixel_moments_matches_moments_of_pixel_spectra(evaluate_config):
    # thin_disk_pixel_moments and thin_disk_pixel_spectra describe the
    # same galaxy with the same PSF and LSF, so the moment maps must
    # match the moments of the spectral cube. The channels hold the mean
    # of the lines over each channel, which adds the variance of a
    # channel (step^2 / 12) to the lines: the spectral cube has channels
    # of 10, and the cube of the moment maps of 1 (the default).
    run = evaluate_config(REFERENCE_DIR / 'thin_disk_pixel_moments.yaml')
    scube = np.load(REFERENCE_DIR / 'thin_disk_pixel_spectra.npz')['model_0_spectra_d']
    moment1, moment2, intensity = moments_from_scube(
        scube.astype(np.float64), spec_step=10)
    moment2 = np.sqrt(moment2 ** 2 - 10 ** 2 / 12 + 1 ** 2 / 12)
    bright = intensity > 0.05 * intensity.max()
    for order, expected in ((1, moment1), (2, moment2)):
        np.testing.assert_allclose(
            run.read(run.product('model', item=f'moment{order}')).data[
                bright], expected[bright],
            atol=0.01, err_msg=f"moment {order}")


def evaluate_mmaps(driver, observation, **properties):
    """
    The moment maps of a thin disk with a constant velocity dispersion
    of 20, seen by the given observation, with the given parameter
    properties.
    """
    from gbkfit.model import galaxy_parser
    from gbkfit.observation import ObservationGroup
    from gbkfit.params import ParamSpace
    galaxy = galaxy_parser.load(dict(components=[dict(
        type='line_thin_disk', loose=False, tilted=False,
        rnodes=list(range(0, 12)),
        rptraits=dict(type='exponential'),
        vptraits=dict(type='arctan', direction='tan'),
        dptraits=dict(type='uniform'))]))
    group = ObservationGroup([galaxy], [observation])
    params = ParamSpace.from_properties(group.pdescs(), dict(
        vsys=0, xpos=0, ypos=0, posa=30, incl=60,
        rpt_a=1, rpt_s=4, vpt_rt=2, vpt_vt=40, dpt_a=20) | properties)
    return group.plan(driver).model_h(params.evaluate())[0]


def test_higher_moments_of_a_gaussian_line(driver):
    # Without a PSF and an LSF, every spaxel of a thin disk has a single
    # Gaussian line, so its third central moment is zero and its fourth
    # is 3 sigma^4, where sigma is the moment 2 map. A spectral step
    # other than 1 checks that the moments are scaled correctly. The
    # channels hold the mean of the line over each channel, which adds
    # the variance of a channel (step^2 / 12) to that of the line.
    from gbkfit.observation import ObservationPixelMoments
    observation = ObservationPixelMoments(
        size=(32, 32),
        spectral=SpectralAxis(size=81, step=5, convention='relativistic'),
        orders=(1, 2, 3, 4))
    mmaps = evaluate_mmaps(driver, observation)
    # One mask for all moments: where the moments are defined.
    # Without spatial weights, all weights are 1.
    for key in ('moment1', 'moment2', 'moment3', 'moment4'):
        defined = np.isfinite(mmaps[key].data)
        np.testing.assert_array_equal(mmaps[key].mask, defined)
        np.testing.assert_array_equal(mmaps[key].weights, 1)
    sigma = mmaps['moment2'].data
    disk = np.isfinite(sigma)
    assert disk.sum() > 100
    np.testing.assert_allclose(
        sigma[disk], np.sqrt(20 ** 2 + 5 ** 2 / 12), rtol=1e-3)
    np.testing.assert_allclose(
        mmaps['moment3'].data[disk], 0, atol=1e-3 * 20 ** 3)
    np.testing.assert_allclose(
        mmaps['moment4'].data[disk], 3 * sigma[disk] ** 4, rtol=1e-2)


def test_moment_maps_of_a_galaxy_at_a_high_velocity(driver):
    # B24: the spectral axis was fixed at +-500 around 0. With one
    # around the systemic velocity, the velocity at the centre is vsys.
    from gbkfit.observation import ObservationPixelMoments
    observation = ObservationPixelMoments(
        size=(32, 32),
        spectral=SpectralAxis(
            size=201, step=2, rval=1500, convention='relativistic'))
    mmaps = evaluate_mmaps(driver, observation, vsys=1500)
    centre = mmaps['moment1'].data[15:17, 15:17]
    np.testing.assert_allclose(centre, 1500, atol=15)


@pytest.mark.parametrize('dispersion, size', [
    (None, 401), (20.0, 401), (150.0, 551)])
def test_spectral_axis_from_the_data(dispersion, size):
    # The spectral axis covers the range of moment1 (1400 to 1600), and
    # three times the largest dispersion on each side: that of moment2,
    # but at least 100 km/s (also without moment2), so that the lines of
    # the model are not cut when its dispersion differs from the data's
    from gbkfit.dataset import Data
    from gbkfit.dataset import DatasetPixelMoments
    from gbkfit.observation import ObservationPixelMoments
    velocity = np.linspace(1400, 1600, 32 * 32).reshape(32, 32)
    maps = {0: Data(np.ones((32, 32))), 1: Data(velocity)}
    if dispersion is not None:
        maps[2] = Data(np.full((32, 32), dispersion))
    spectral = ObservationPixelMoments.from_data(
        DatasetPixelMoments(maps),
        spectral=SpectralAxis(step=2, convention='relativistic')).spectral()
    assert (spectral.rval(), spectral.step(), spectral.size()) == (
        1500, 2, size)


def test_spectral_axis_leaves_out_bad_moments(caplog):
    # A value of moment1 far beyond the others, or of moment2, does not
    # make the axis long (here 1 km/s channels): as without them, and a
    # warning
    from gbkfit.dataset import Data
    from gbkfit.dataset import DatasetPixelMoments
    from gbkfit.observation import ObservationPixelMoments
    velocity = np.linspace(1400, 1600, 32 * 32).reshape(32, 32)
    dispersion = np.full((32, 32), 50.0)
    velocity[5, 5], dispersion[0, 1] = 90000, 3000
    dataset = DatasetPixelMoments(
        {0: Data(np.ones((32, 32))), 1: Data(velocity), 2: Data(dispersion)})
    spectral = ObservationPixelMoments.from_data(
        dataset, spectral=SpectralAxis(convention='relativistic')).spectral()
    assert (spectral.rval(), spectral.size()) == (1500, 801)
    assert "1 values of moment1 are beyond" in caplog.text


@pytest.mark.parametrize('given, size, rval', [
    # The centre of the data's range (1100 to 1900) with a given size
    (dict(size=401), 401, 1500),
    # A size that covers the range around a given centre
    (dict(rval=1450), 451, 1450),
    # A given channel of the axis centred on the range
    (dict(rpix=0), 401, 1100),
    (dict(rpix=10, size=401), 401, 1120),
    # A size that covers the range from the first channel, of a given
    # channel and velocity (1000 to 1900)
    (dict(rpix=0, rval=1000), 451, 1000)])
def test_spectral_axis_partly_from_the_data(given, size, rval):
    from gbkfit.dataset import Data
    from gbkfit.dataset import DatasetPixelMoments
    from gbkfit.observation import ObservationPixelMoments
    velocity = np.linspace(1400, 1600, 32 * 32).reshape(32, 32)
    dataset = DatasetPixelMoments(
        {0: Data(np.ones((32, 32))), 1: Data(velocity)})
    spectral = ObservationPixelMoments.from_data(
        dataset, spectral=SpectralAxis(
            step=2, convention='relativistic', **given)).spectral()
    assert (spectral.size(), spectral.rval()) == (size, rval)


def test_at_least_one_moment_order():
    # The moments kernel reads past an empty list of orders
    from gbkfit.observation import ObservationPixelMoments
    with pytest.raises(ValueError, match=(
            "orders: must be a list of at least 1 value")):
        ObservationPixelMoments(
            size=(8, 8), orders=[],
            spectral=SpectralAxis(convention='relativistic'))


@pytest.mark.parametrize('velocities, cut', [
    # Lines of a dispersion of 10, on an axis from -100 to 100
    ((0, 60, -60), 0), ((0, 80, 0), 1), ((0, 80, -120), 2)])
def test_lines_cut_by_the_spectral_axis_have_a_warning(
        driver, caplog, velocities, cut):
    # Of the first model that has them, and not of data; a spectrum
    # below the flux floor does not count
    from gbkfit.moments import MomentsPlan
    axis = np.arange(-100, 101, 2)[:, None]
    cube = np.exp(-0.5 * ((axis - np.array(velocities + (100,))) / 10) ** 2)
    cube[:, -1] *= 1e-4
    cube = driver.mem_copy_h2d(cube[:, None, :].copy())
    plan = MomentsPlan(driver, (4, 1), (0, 1), 1e-3, 'moments', np.float64)
    args = (1, 1, 2), (0, 0, -100), cube, None
    plan.measure(*args)
    assert not caplog.records
    plan.evaluate(*args)
    plan.evaluate(*args)
    messages = [record.getMessage() for record in caplog.records]
    assert messages == [
        f"the spectral axis cuts the lines of the model in {cut} of 3 "
        f"spectra: raise the size of the option spectral of the observation "
        f"(101)"] * bool(cut)


def test_a_galaxy_too_fast_for_the_spectral_axis_has_a_warning(
        driver, caplog):
    from gbkfit.observation import ObservationPixelMoments
    observation = ObservationPixelMoments(
        size=(32, 32),
        spectral=SpectralAxis(size=401, convention='relativistic'))
    evaluate_mmaps(driver, observation)
    assert not caplog.records
    evaluate_mmaps(driver, observation, vpt_vt=250)
    assert "the spectral axis cuts the lines of the model" in caplog.text


def test_a_cube_without_flux_somewhere_is_a_failed_model(driver):
    # A spectrum below the flux floor has no moments (a value missing
    # from the model); one whose flux is not a number is a model that
    # failed, but missing from data
    from gbkfit.moments import MomentsPlan
    from gbkfit.params import ModelEvaluationError
    plan = MomentsPlan(driver, (3, 2), (0, 1), 0.01, 'moments', np.float64)
    cube = np.ones((5, 2, 3))
    cube[:, 0, 0] = 0
    maps = plan.evaluate((1, 1, 10), (0, 0, -20), driver.mem_copy_h2d(cube),
                         None)
    assert driver.mem_copy_d2h(maps.mask)[0, 0] == 0
    cube[2, 1, 1] = np.nan
    with pytest.raises(ModelEvaluationError, match="1 of its spectra"):
        plan.evaluate((1, 1, 10), (0, 0, -20), driver.mem_copy_h2d(cube),
                      None)
    maps = plan.measure((1, 1, 10), (0, 0, -20), driver.mem_copy_h2d(cube),
                        None)
    assert driver.mem_copy_d2h(maps.mask).tolist() == [[0, 1, 1], [1, 0, 1]]
