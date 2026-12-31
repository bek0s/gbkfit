"""
Tests for the disks of clouds against the smooth disks (the
configurations mcdisk and smdisk).
"""

import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import ruamel.yaml

from gbkfit.config import ConfigError
from gbkfit.model import Extras
from modelutils import config_group_plan


CONFIG_DIR = pathlib.Path(__file__).parents[1] / 'data' / 'mcdisk_vs_smdisk'

# Two different random realisations of the mcdisk differ by about 5e-3.
# The same realisation on two drivers differs only by float rounding
# (on one driver, not at all: its clouds add up in fixed point).
SAME_REALISATION = 1e-5


def with_options(component, options):
    """
    The configuration of a component with the given options instead of
    its own; those of its density and kinematics replace only the traits
    they give.
    """
    parts = {
        key: component[key] | options[key]
        for key in ('density', 'kinematics') if key in options}
    return component | options | parts


# The parameters of a disk whose tail holds no flux that matters, for
# the tests of the flux of all its clouds in the cube: its rings go to
# 16.7 scale lengths (the few clouds of a tail could land off the grid)
NO_TAIL = dict(rpt_s=1.2)


def clouds(nclouds, seed=0, sampling='quasi'):
    """
    The option clouds of a disk of clouds of the given number of clouds,
    seed and sampling.
    """
    return dict(clouds=dict(
        type='fixed_count', nclouds=nclouds, seed=seed, sampling=sampling))


def evaluate_disk(
        disk, driver_type, component=None, properties=None, out_extra=None,
        dtype='float32'):
    """
    Evaluate the 'mcdisk' or 'smdisk' configuration with the given
    driver, and return its model cube. The options of the component
    (see with_options) and the parameter properties of the configuration
    can be overridden, and the type of its values given. The extra
    outputs go to out_extra, if given.
    """
    import gbkfit.params
    config = ruamel.yaml.YAML(typ='safe').load(CONFIG_DIR / f'{disk}.yaml')
    config['driver'] = dict(type=driver_type)
    config['observations'][0]['dtype'] = dtype
    components = config['galaxies'][0]['components']
    components[0] = with_options(components[0], component or {})
    plan = config_group_plan(config)
    params = gbkfit.params.ParamSpace.from_properties(
        plan.group().pdescs(),
        config['params']['properties'] | (properties or {}))
    data = plan.model_h(params.evaluate(), out_extra)
    return data[0]['spectra'].data


def velocity_field(scube):
    """
    Intensity-weighted mean velocity of every spaxel of a spectral cube,
    in units of channels from the central channel. Also return the total
    intensity of every spaxel.
    """
    channels = np.arange(scube.shape[0]) - (scube.shape[0] - 1) / 2
    intensity = scube.sum(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        velocity = np.tensordot(channels, scube, axes=1) / intensity
    return velocity, intensity


def relative_difference(actual, desired):
    return np.linalg.norm(actual - desired) / np.linalg.norm(desired)


@pytest.mark.parametrize('posa', [30, 120, 250])
def test_mcdisk_velocity_field_matches_smdisk(driver, posa):
    # An off-centre thick disk, with more clouds to reduce the noise
    properties = dict(posa=posa, xpos=5, ypos=-3, vsys=50)
    smdisk = evaluate_disk('smdisk', driver.type(), properties=properties)
    mcdisk = evaluate_disk(
        'mcdisk', driver.type(), clouds(7_900_000), properties)
    smdisk_velocity, smdisk_intensity = velocity_field(smdisk)
    mcdisk_velocity, mcdisk_intensity = velocity_field(mcdisk)
    # Compare where the disk is bright enough for little Monte Carlo
    # noise
    bright = smdisk_intensity > 0.05 * smdisk_intensity.max()
    difference = mcdisk_velocity[bright] - smdisk_velocity[bright]
    # The velocities span about +-18 channels; the noise is ~0.015
    assert np.sqrt(np.mean(difference ** 2)) < 0.1
    assert relative_difference(mcdisk_intensity, smdisk_intensity) < 0.02


@pytest.mark.parametrize('zmax', [16, 4], ids=['wide', 'truncated'])
@pytest.mark.parametrize('height, shape', [
    ('exponential', {}), ('gauss', {}), ('sech2', {}),
    ('ggauss', dict(rht_b=1.5)), ('ggauss', dict(rht_b=0.6)),
    ('moffat', dict(rht_b=2.5)), ('moffat', dict(rht_b=0.8))],
    ids=['exponential', 'gauss', 'sech2', 'ggauss', 'ggauss_heavy_tails',
         'moffat', 'moffat_heavy_tails'])
def test_mcdisk_vertical_profile_matches_smdisk(driver, height, shape, zmax):
    # An almost edge-on thick disk, with more clouds to reduce the
    # noise. Its image does not depend on the velocity field, so it is
    # not affected by the position angle bug. Its profile is cut at
    # zmax: far (8 scale heights), or at 2 scale heights. The heavy
    # tails of a ggauss of shape 0.6 and of a Moffat of shape 0.8 reach
    # far beyond 5 scale heights.
    component = dict(rhtraits=dict(type=height, zmax=zmax))
    properties = dict(incl=85, rht_s=2) | shape
    mcdisk = evaluate_disk(
        'mcdisk', driver.type(), component | clouds(7_900_000), properties)
    smdisk = evaluate_disk('smdisk', driver.type(), component, properties)
    # The Monte Carlo noise is about 0.5%; a wrong profile gives 10-15%
    assert relative_difference(mcdisk.sum(0), smdisk.sum(0)) < 0.02


# A vertical distortion of the midplane at every node of the configs
DISTORTION = dict(zptraits=dict(type='nw_uniform', zmax=4))
DISTORTED = dict(zpt_a=[2.0] * 11)


def test_mcdisk_vertical_distortion_matches_smdisk(driver):
    # A distortion lifts the midplane of both disks the same way
    properties = DISTORTED | dict(incl=80)
    smdisk = evaluate_disk('smdisk', driver.type(), DISTORTION, properties)
    mcdisk = evaluate_disk(
        'mcdisk', driver.type(), DISTORTION | clouds(7_900_000), properties)
    flat = evaluate_disk(
        'smdisk', driver.type(), DISTORTION, properties | dict(
            zpt_a=[0.0] * 11))
    assert relative_difference(smdisk.sum(0), flat.sum(0)) > 0.1
    assert relative_difference(mcdisk.sum(0), smdisk.sum(0)) < 0.02


def test_mcdisk_height_traits_of_a_distorted_disk_match_smdisk(driver):
    # The velocity height traits depend on the height above the
    # (distorted) midplane, in both disks
    component = DISTORTION | dict(
        vhtraits=dict(type='exponential'))
    properties = DISTORTED | dict(vht_s=1)
    smdisk = evaluate_disk('smdisk', driver.type(), component, properties)
    mcdisk = evaluate_disk(
        'mcdisk', driver.type(), component | clouds(7_900_000), properties)
    smdisk_velocity, smdisk_intensity = velocity_field(smdisk)
    mcdisk_velocity, _ = velocity_field(mcdisk)
    bright = smdisk_intensity > 0.05 * smdisk_intensity.max()
    difference = mcdisk_velocity[bright] - smdisk_velocity[bright]
    assert np.sqrt(np.mean(difference ** 2)) < 0.1


@pytest.mark.parametrize('height', ['exponential', 'gauss', 'uniform'])
def test_mcdisk_flux_does_not_depend_on_height_profile(driver, height):
    # All clouds carry the same flux, and with these thin profiles they
    # all land inside the cube, so the total flux must be the same.
    sech2 = dict(rhtraits=dict(type='sech2', zmax=8))
    other = dict(rhtraits=dict(type=height, zmax=8))
    reference = evaluate_disk('mcdisk', driver.type(), sech2, NO_TAIL)
    total = evaluate_disk('mcdisk', driver.type(), other, NO_TAIL)
    assert total.sum() == pytest.approx(reference.sum(), rel=1e-5)


def test_mcdisk_map_matches_smdisk(driver):
    # A map of cells of both signs on top of the exponential: its
    # clouds, drawn by cell and uniform in each, make the image of the
    # smooth disk (to about 1.3%: the smooth disk takes the density at
    # the centres of its 1 arcsec pixels, which blurs the edges of the
    # cells; 0.25% with pixels of 0.5)
    rng = np.random.default_rng(5)
    density = dict(
        rptraits=[
            dict(type='exponential'),
            dict(type='map', size=[6, 4], step=3.0)],
        rhtraits=[dict(type='sech2', zmax=8), dict(type='sech2', zmax=8)])
    properties = dict(
        rpt2_a=rng.uniform(0.2, 1, 24) * np.where(np.arange(24) == 7, -1, 1),
        rht2_s=1)
    smdisk = evaluate_disk(
        'smdisk', driver.type(), dict(**density), properties)
    mcdisk = evaluate_disk(
        'mcdisk', driver.type(), dict(**density) | clouds(7_000_000),
        properties)
    assert relative_difference(mcdisk.sum(axis=0), smdisk.sum(axis=0)) < 0.02


def test_mcdisk_clouds_follow_a_steep_density_across_their_rings(driver):
    # Rings 2 arcsec wide on an exponential of scale 1.5, whose density
    # changes by e^(4/3) across a ring: the clouds follow it (as the
    # smooth disk, which evaluates it at every voxel), not its value at
    # the middle of each ring
    component = dict(rnodes=dict(max=20, sep=4), rstep=2)
    properties = dict(rpt_s=1.5, incl=30)
    mcdisk = evaluate_disk(
        'mcdisk', driver.type(), component | clouds(1_400_000), properties)
    smdisk = evaluate_disk('smdisk', driver.type(), component, properties)
    assert relative_difference(mcdisk.sum(0), smdisk.sum(0)) < 0.02


def test_mcdisk_same_on_all_drivers(driver):
    # Every driver draws the same random numbers for every cloud
    cube = evaluate_disk('mcdisk', driver.type())
    reference = evaluate_disk('mcdisk', 'host')
    assert relative_difference(cube, reference) < SAME_REALISATION


# Evaluates the mcdisk configuration with the given driver, and saves
# the model cube. Arguments: driver type, output file.
_EVALUATE_SCRIPT = """
import sys
import numpy as np
from test_mcdisk import evaluate_disk
np.save(sys.argv[2], evaluate_disk('mcdisk', sys.argv[1]))
"""


def test_mcdisk_does_not_depend_on_thread_count(tmp_path):
    # Not by a bit: the threads add the clouds in fixed point
    cubes = []
    for threads in (1, 3):
        output = tmp_path / f'threads_{threads}.npy'
        subprocess.run(
            [sys.executable, '-c', _EVALUATE_SCRIPT, 'host', str(output)],
            env=os.environ | dict(OMP_NUM_THREADS=str(threads)),
            cwd=pathlib.Path(__file__).parent, check=True)
        cubes.append(np.load(output))
    np.testing.assert_array_equal(cubes[1], cubes[0])


def extra_values(extras):
    """The values of extra outputs, by their names and ids."""
    return {
        (extra.name, tuple(sorted(extra.ids.items()))):
            np.asarray(getattr(extra.value, 'data', extra.value))
        for extra in extras.find()}


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_mcdisk_gives_the_same_bits_every_time(driver, dtype):
    # The threads add the clouds in any order, in fixed point: the model
    # and its maps of density, velocity and dispersion (fits take
    # finite differences of the model, which would amplify the rounding
    # of float sums in a different order)
    models = []
    for _ in range(2):
        extras = Extras()
        cube = evaluate_disk(
            'mcdisk', driver.type(), out_extra=extras, dtype=dtype)
        models.append((cube, extra_values(extras)))
    (cube, extras), (again, extras_again) = models
    assert cube.dtype == dtype and cube.any()
    np.testing.assert_array_equal(again, cube)
    assert {name for name, _ in extras} >= {'bdata', 'vdata', 'ddata'}
    assert extras_again.keys() == extras.keys()
    for key, value in extras.items():
        np.testing.assert_array_equal(extras_again[key], value, str(key))


def test_mcdisk_sums_out_of_their_range_give_nan(driver):
    # A velocity beyond the range of the fixed-point sums of the
    # velocity map (far beyond that of light) turns all the outputs of
    # the clouds to NaN, rather than letting the sums wrap around; the
    # next evaluation of the same plan is clean again
    import gbkfit.params
    config = ruamel.yaml.YAML(typ='safe').load(CONFIG_DIR / 'mcdisk.yaml')
    config['driver'] = dict(type=driver.type())
    plan = config_group_plan(config)

    def brightness(**properties):
        params = gbkfit.params.ParamSpace.from_properties(
            plan.group().pdescs(),
            config['params']['properties'] | properties)
        extras = Extras()
        plan.model_h(params.evaluate(), extras)
        return extras.get('bdata', component='component0').data

    assert np.isnan(brightness(vpt_vt=1e15)).all()
    assert np.isfinite(brightness()).all()


# (the kernels count the clouds in int32, of up to 16 density traits)
@pytest.mark.parametrize('nclouds', [0, 2 * 10**8])
def test_mcdisk_nclouds_must_be_in_range(nclouds):
    with pytest.raises(
            Exception, match="nclouds: must be at least 1 and at most "
                             "100000000; it is"):
        evaluate_disk('mcdisk', 'host', clouds(nclouds))


def test_mcdisk_without_clouds(driver):
    # A disk with zero flux has no clouds; its model is empty
    cube = evaluate_disk('mcdisk', driver.type(), properties=dict(rpt_a=0))
    assert not cube.any()


@pytest.mark.parametrize('sampling, apart', [
    ('quasi', 3e-5), ('random', 1e-3)])
def test_mcdisk_seed(driver, sampling, apart):
    # The seed (0 by default) selects the realisation of the clouds:
    # quasi-random ones differ less (two of 1.6 million by about 1e-4,
    # random ones by 3e-3)
    default = evaluate_disk(
        'mcdisk', driver.type(), clouds(1_600_000, sampling=sampling),
        NO_TAIL)
    seed0 = evaluate_disk(
        'mcdisk', driver.type(), clouds(1_600_000, 0, sampling), NO_TAIL)
    seed1 = evaluate_disk(
        'mcdisk', driver.type(), clouds(1_600_000, 1, sampling), NO_TAIL)
    np.testing.assert_array_equal(seed0, default)
    assert relative_difference(seed1, default) > apart
    # Different realisations of the same disk
    assert seed1.sum() == pytest.approx(default.sum(), rel=1e-5)


@pytest.mark.parametrize('amplitude', [0.3, -0.3])
@pytest.mark.parametrize('order', [0, 2])
def test_mcdisk_harmonic_brightness_matches_smdisk(driver, order, amplitude):
    # An exponential disk plus a harmonic of the given order (a ring for
    # order 0). The clouds of a harmonic carry the sign of cos(k(t -
    # p)).
    component = dict(
        clouds=dict(type='fixed_count', nclouds=50_000_000),
        rptraits=[
            dict(type='exponential'), dict(type='nw_harmonic', order=order)],
        rhtraits=[dict(type='sech2', zmax=8), dict(type='sech2', zmax=8)])
    properties = dict(rpt2_a=[amplitude] * 11, rht2_s=1) | (
        dict(rpt2_p=[40] * 11) if order else {})
    mcdisk = evaluate_disk('mcdisk', driver.type(), component, properties)
    del component['clouds']
    smdisk = evaluate_disk('smdisk', driver.type(), component, properties)
    assert relative_difference(mcdisk.sum(0), smdisk.sum(0)) < 0.02


def test_mcdisk_spiral_wave_density_matches_smdisk(driver):
    # An exponential disk plus the density of a spiral density wave of 3
    # arms in its rotation, whose clouds in each ring are those of the
    # harmonic of its phase there. The arms (the disk without the plain
    # exponential) are 7% of its light: two realisations of them differ
    # by about 7%, and a wrong phase by about 100%.
    component = dict(
        clouds=dict(type='fixed_count', nclouds=4_650_000),
        rptraits=[dict(type='exponential'), dict(type='spiral', order=3)],
        rhtraits=[dict(type='sech2', zmax=8), dict(type='sech2', zmax=8)])
    properties = dict(rpt2_p=40, rpt2_c=100, rpt2_e=0.3, rpt2_o=0, rht2_s=1)
    mcdisk = evaluate_disk('mcdisk', driver.type(), component, properties)
    del component['clouds']
    smdisk = evaluate_disk('smdisk', driver.type(), component, properties)
    plain = evaluate_disk('smdisk', driver.type())
    assert relative_difference(
        (mcdisk - plain).sum(0), (smdisk - plain).sum(0)) < 0.15


@pytest.mark.parametrize('p', [0, 90, -90, 180, 270])
def test_mcdisk_azimuthal_selection_matches_smdisk(driver, p):
    # Only the azimuths within s / 2 of p are kept, for any p. A third
    # of the disk is kept, so more clouds keep the noise down.
    component = dict(sptraits=dict(type='azrange'))
    properties = dict(spt_p=p, spt_s=120)
    mcdisk = evaluate_disk(
        'mcdisk', driver.type(), component | clouds(16_000_000), properties)
    smdisk = evaluate_disk('smdisk', driver.type(), component, properties)
    # The smooth disk selects whole pixels at the edges of the range,
    # which differs by about 2.5%; a wrong range gives 50-100%
    assert relative_difference(mcdisk.sum(0), smdisk.sum(0)) < 0.05


@pytest.mark.parametrize('outer, nclouds', [
    (0, 3_950_000), (-0.3, 49_000_000)], ids=['negative', 'mixed'])
def test_mcdisk_negative_brightness_matches_smdisk(driver, outer, nclouds):
    # A negative exponential disk, or a positive one whose outer rings
    # are made negative by a second trait: the clouds of a negative ring
    # carry negative flux
    component = dict(
        clouds=dict(type='fixed_count', nclouds=nclouds),
        rptraits=[dict(type='exponential'), dict(type='nw_uniform')],
        rhtraits=[dict(type='sech2', zmax=8), dict(type='sech2', zmax=8)])
    properties = dict(
        rpt_a=-1 if not outer else 1,
        rpt2_a=[0] * 5 + [outer] * 6, rht2_s=1)
    mcdisk = evaluate_disk('mcdisk', driver.type(), component, properties)
    del component['clouds']
    smdisk = evaluate_disk('smdisk', driver.type(), component, properties)
    assert relative_difference(mcdisk.sum(0), smdisk.sum(0)) < 0.02


def test_mcdisk_flux_does_not_depend_on_the_number_of_clouds(driver):
    # The clouds of each pool share its flux exactly, also when there
    # are fewer clouds than pools (each pool has one)
    totals = [
        evaluate_disk(
            'mcdisk', driver.type(), clouds(nclouds), NO_TAIL).sum()
        for nclouds in (100_000, 1000, 1)]
    np.testing.assert_allclose(totals[1:], totals[0], rtol=1e-4)


def test_mcdisk_harmonic_clouds_take_the_sign_of_the_harmonic(driver):
    # A harmonic alone (the exponential has no flux), with a few clouds
    # per pixel. The clouds are drawn where the harmonic is bright, each
    # with its sign, so where it is clearly positive or negative, the
    # brightness before the PSF has its sign in every pixel.
    component = dict(
        rptraits=[dict(type='exponential'), dict(type='nw_harmonic', order=2)],
        rhtraits=[dict(type='sech2', zmax=8), dict(type='sech2', zmax=8)])
    properties = dict(rpt_a=0, rpt2_a=[1] * 11, rpt2_p=[40] * 11, rht2_s=1)
    brightness = {}
    for disk, options in [('mcdisk', clouds(8000)), ('smdisk', {})]:
        extra = Extras()
        evaluate_disk(
            disk, driver.type(), component | options, properties, extra)
        bdata = extra.get('bdata', component='component0').data
        brightness[disk] = bdata.sum(0)
    smdisk = brightness['smdisk']
    clear = np.abs(smdisk) > 0.5 * np.abs(smdisk).max()
    mcdisk = brightness['mcdisk'][clear]
    expected = np.sign(smdisk[clear])
    has_clouds = mcdisk != 0
    assert has_clouds.sum() > 100
    np.testing.assert_array_equal(
        np.sign(mcdisk[has_clouds]), expected[has_clouds])


def test_mcdisk_velocity_is_the_mean_of_the_clouds(driver):
    # The velocity of each voxel is the mean of those of its clouds,
    # weighted by their flux. Without a PSF and an LSF, the spectrum of
    # a spaxel is the sum of the lines of its clouds, so its first
    # moment is the brightness-weighted mean of the velocity along z
    # (the lines are within the spectral axis).
    import gbkfit.params
    config = ruamel.yaml.YAML(typ='safe').load(CONFIG_DIR / 'mcdisk.yaml')
    config['driver'] = dict(type=driver.type())
    observation = config['observations'][0]
    observation['instrument'] = {}
    observation |= dict(
        type='pixel_spectra', size=[48, 48], step=[1, 1],
        spectral=dict(size=120, step=5, convention='relativistic'))
    plan = config_group_plan(config)
    params = gbkfit.params.ParamSpace.from_properties(
        plan.group().pdescs(), config['params']['properties'])
    extra = Extras()
    scube = plan.model_h(params.evaluate(), extra)[0]['spectra'].data
    velocities = (np.arange(120) - 59.5) * 5
    intensity = scube.sum(axis=0)
    bright = intensity > 0.01 * intensity.max()
    moment1 = np.tensordot(velocities, scube, axes=1)[bright] / \
        intensity[bright]
    brightness = extra.get('bdata', component='component0').data
    velocity = np.nan_to_num(extra.get('vdata', component='component0').data)
    mean = (brightness * velocity).sum(0)[bright] / \
        brightness.sum(0)[bright]
    np.testing.assert_allclose(mean, moment1, atol=0.05)


# Two blobs, the second negative, inside the disk (radius 20)
BLOBS = dict(
    rpt_r=[6.0, 11.0], rpt_t=[30.0, 200.0], rpt_a=[1.0, -0.4],
    rpt_s=[2.0, 3.0], rpt_q=[0.6, 0.8], rpt_p=[20.0, 70.0])


@pytest.mark.parametrize('mixture, shape', [
    ('mixture_exponential', None), ('mixture_gauss', None),
    ('mixture_ggauss', 0.8), ('mixture_ggauss', 1.5),
    ('mixture_ggauss', 3.0), ('mixture_moffat', 2.5)])
def test_mcdisk_mixture_brightness_matches_smdisk(driver, mixture, shape):
    # Each cloud is drawn from a blob chosen by its flux, and carries
    # the sign of its amplitude (the shapes of ggauss cover both ways of
    # drawing its gamma variates: shape 2 / b above and below 1). The
    # nearest deposit, so that the blur of the linear one (a box of one
    # pixel more) leaves the drawing alone: the flat-topped blobs of
    # shape 3 are 1.5% off the smooth disk with it, 3.1% with the linear
    # one, whatever the seed and number of clouds
    component = dict(
        clouds=dict(type='fixed_count', nclouds=5_500_000, deposit='nearest'),
        rptraits=dict(type=mixture, nblobs=2),
        rhtraits=dict(type='sech2', zmax=8))
    properties = BLOBS | (dict(rpt_b=[shape, shape]) if shape else {})
    mcdisk = evaluate_disk('mcdisk', driver.type(), component, properties)
    del component['clouds']
    smdisk = evaluate_disk('smdisk', driver.type(), component, properties)
    assert relative_difference(mcdisk.sum(0), smdisk.sum(0)) < 0.03


@pytest.mark.parametrize('type_, params', [
    ('gauss_ring', dict(r=9, s=1.5)),
    ('broken_exponential', dict(s1=8, s2=2, rb=9, w=0.5)),
    ('core_sersic', dict(re=8, n=3, rb=3, g=0.5, b=4)),
    ('ferrers', dict(rout=11, b=2))])
def test_mcdisk_curve_brightness_matches_smdisk(driver, type_, params):
    # The clouds of each ring are drawn along the curve, of most of the
    # light
    component = dict(
        rptraits=[dict(type='exponential'), dict(type=type_)],
        rhtraits=dict(type='sech2', zmax=8))
    properties = dict(rpt_a=0.1, rpt2_a=2) | {
        f'rpt2_{name}': value for name, value in params.items()}
    mcdisk = evaluate_disk(
        'mcdisk', driver.type(), component | clouds(7_900_000), properties)
    smdisk = evaluate_disk('smdisk', driver.type(), component, properties)
    assert relative_difference(mcdisk.sum(0), smdisk.sum(0)) < 0.02


def test_mcdisk_distortion_brightness_matches_smdisk(driver):
    # A ring brighter around an azimuth: the clouds of each ring are
    # drawn around it, within the arc length s
    component = dict(
        clouds=dict(type='fixed_count', nclouds=15_000_000),
        rptraits=[dict(type='exponential'), dict(type='nw_distortion')],
        rhtraits=[dict(type='sech2', zmax=8), dict(type='sech2', zmax=8)])
    properties = dict(
        rpt2_a=[0.5] * 11, rpt2_p=[60] * 11, rpt2_s=[3] * 11, rht2_s=1)
    mcdisk = evaluate_disk('mcdisk', driver.type(), component, properties)
    del component['clouds']
    smdisk = evaluate_disk('smdisk', driver.type(), component, properties)
    assert relative_difference(mcdisk.sum(0), smdisk.sum(0)) < 0.03


def test_mcdisk_dispersion_mixture_matches_smdisk(driver):
    # Dispersion traits are evaluated at the clouds, like at the voxels
    component = dict(
        clouds=dict(type='fixed_count', nclouds=16_000_000),
        dptraits=[
        dict(type='uniform'), dict(type='mixture_gauss', nblobs=2)])
    properties = {
        'dpt_a': 10, **{k.replace('rpt_', 'dpt2_'): v
                        for k, v in BLOBS.items()}}
    properties['dpt2_a'] = [60.0, 30.0]
    mcdisk = evaluate_disk('mcdisk', driver.type(), component, properties)
    del component['clouds']
    smdisk = evaluate_disk('smdisk', driver.type(), component, properties)
    assert relative_difference(mcdisk, smdisk) < 0.05


def test_mcdisk_dispersion_directions_match_smdisk(driver):
    # The dispersion of a cloud is the velocity ellipsoid on its line of
    # sight, as that of a voxel
    component = dict(
        clouds=dict(type='fixed_count', nclouds=16_000_000),
        dptraits=[
        dict(type='uniform', direction='rad'),
        dict(type='uniform', direction='tan'),
        dict(type='uniform', direction='ver')])
    properties = dict(dpt_a=40, dpt2_a=20, dpt3_a=10)
    mcdisk = evaluate_disk('mcdisk', driver.type(), component, properties)
    del component['clouds']
    smdisk = evaluate_disk('smdisk', driver.type(), component, properties)
    assert relative_difference(mcdisk, smdisk) < 0.05


def test_mcdisk_moffat_blobs_need_a_finite_flux(driver):
    # b > 1 is their valid range: b <= 1 is refused before the model
    component = dict(rptraits=dict(type='mixture_moffat', nblobs=2),
                     rhtraits=dict(type='sech2', zmax=8))
    with pytest.raises(ConfigError, match=r"'rpt_b\[1\]' is 0.9, outside"):
        evaluate_disk('mcdisk', driver.type(), component,
                      BLOBS | dict(rpt_b=[2.0, 0.9]))


def test_fixed_counts():
    from gbkfit.model.components.disks.clouds import fixed_counts
    # Each density trait has nclouds, shared evenly by its pools, at
    # least one each
    np.testing.assert_array_equal(
        fixed_counts(600, [3, 1]), [200, 200, 200, 600])
    np.testing.assert_array_equal(fixed_counts(2, [3]), [1, 1, 1])


def _rings_case(driver_type, clouds_):
    """
    A thick disk of clouds of a node-wise density, whose rings have a
    pool of clouds each, in an image, on a driver of the given type,
    with the given option clouds (of the seed 3).
    """
    return dict(
        driver=dict(type=driver_type),
        observation=dict(type='pixel_brightness', size=[40, 40], step=0.5),
        galaxy=dict(components=[dict(
            type='continuum_thick_disk',
            clouds=clouds_ | dict(seed=3),
            loose=False, tilted=False,
            rnodes=list(range(0, 10)),
            rptraits=dict(type='nw_uniform'),
            rhtraits=dict(type='gauss', zmax=1))]))


# The clouds of each type, of about 100000 clouds in _rings_case of a
# density of 1 (a flux of about 1270, 1018 of it in the tail beyond the
# last node, of the scale of its radius), quasi-random or at random
CLOUD_TYPES = [
    dict(type='fixed_count', nclouds=100_000),
    dict(type='fixed_flux', cflux=0.0125)]
CLOUD_MODES = [
    clouds_ | dict(sampling=sampling)
    for clouds_ in CLOUD_TYPES for sampling in ('quasi', 'random')]


def _mode_id(clouds_):
    """The name of a mode of the clouds in the ids of tests."""
    return f"{clouds_['type']}-{clouds_.get('sampling', 'quasi')}"


@pytest.mark.parametrize('clouds_', CLOUD_MODES, ids=_mode_id)
def test_the_clouds_of_a_pool_stay_when_another_changes(driver, clouds_):
    # Each pool keeps its clouds, of a fixed number, or recounted: more
    # light at one node leaves the clouds of the rings beyond where they
    # were (each cloud draws from the stream of its index in its pool),
    # and those of its own rings take it
    from modelutils import group_plan
    params = dict(
        xpos=0, ypos=0, posa=0, incl=0, rpt_a=np.ones(10), rht_s=0.2)
    plan = group_plan([_rings_case(driver.type(), clouds_)])
    first = plan.model_h(params)[0]['brightness'].data
    params['rpt_a'] = np.where(np.arange(10) == 3, 2.0, 1.0)
    second = plan.model_h(params)[0]['brightness'].data
    y, x = np.indices(first.shape)
    beyond = 0.5 * np.hypot(x - 19.5, y - 19.5) > 5.5
    assert np.any(first[beyond])
    np.testing.assert_allclose(
        second[beyond], first[beyond], rtol=1e-5, atol=1e-7 * first.max())


def test_the_clouds_move_continuously_with_the_density_of_their_ring(
        driver):
    # The clouds of a ring draw their radii by inversion of its density,
    # of one random number each: with a fixed number of clouds, a change
    # of its shape moves them in proportion, and the light changes
    # linearly with it (by rejection, of as many draws as the density
    # decided, some jumped across their ring)
    from modelutils import group_plan
    case = dict(
        driver=dict(type=driver.type()),
        observation=dict(
            type='pixel_brightness', size=[40, 40], step=0.5,
            dtype='float64'),
        galaxy=dict(components=[dict(
            type='continuum_thick_disk',
            clouds=dict(type='fixed_count', nclouds=1_000_000, seed=3),
            loose=False, tilted=False, rnodes=[0, 8], rstep=4,
            rptraits=dict(type='nw_uniform'),
            rhtraits=dict(type='gauss', zmax=1))]))

    def params(change):
        # Two rings, 0-4 and 4-8, of a density linear from a0 at 0 to
        # a1 at 8: the flux of the outer, 2 pi (16 a0 + 56 a1) / 3,
        # stays as a0 + 7 change and a1 - 2 change
        return dict(
            xpos=0, ypos=0, posa=0, incl=0, rht_s=0.2,
            rpt_a=[1 + 7 * change, 1 - 2 * change])

    plan = group_plan([case])

    def model(change):
        return plan.model_h(params(change))[0]['brightness'].data

    first = model(1e-4) - model(0)
    second = model(2e-4) - model(0)
    assert np.linalg.norm(second - 2 * first) < 0.05 * np.linalg.norm(first)


def test_the_tail_moves_continuously_with_its_scale(driver):
    # The clouds of the tail beyond the last node draw their radii by
    # inversion too: with a fixed number of clouds, a change of its
    # scale moves them in proportion, and the light changes linearly
    # with it (from a mixture, chosen by their first random number, some
    # jumped)
    from modelutils import group_plan
    case = dict(
        driver=dict(type=driver.type()),
        observation=dict(
            type='pixel_brightness', size=[64, 64], step=0.5,
            dtype='float64'),
        galaxy=dict(components=[dict(
            type='continuum_thick_disk',
            clouds=dict(type='fixed_count', nclouds=3_000_000, seed=3),
            loose=False, tilted=False, rnodes=[0, 8], rstep=4,
            rptraits=dict(type='nw_uniform'),
            rhtraits=dict(type='gauss', zmax=1))]))

    def params(change):
        # The tail of the scale h = -1 / g, g = (a1 - a6) / (2 a1) the
        # log-slope at 8 of the last interval, 6-8 (a6 = a0 / 4 +
        # 3 a1 / 4): a0 = a1 (1 + 8 / h), and its flux, 2 pi a1 h
        # (8 + h), stays
        h = 2 * (1 + change)
        a1 = 10 / (h * (8 + h))
        a0 = a1 * (1 + 8 / h)
        return dict(
            xpos=0, ypos=0, posa=0, incl=0, rht_s=0.2, rpt_a=[a0, a1])

    plan = group_plan([case])

    def model(change):
        return plan.model_h(params(change))[0]['brightness'].data

    first = model(5e-5) - model(0)
    second = model(1e-4) - model(0)
    assert np.linalg.norm(second - 2 * first) < 0.05 * np.linalg.norm(first)


def sized(clouds_, nclouds, flux, ntraits):
    """
    The option clouds of a mode (see CLOUD_MODES) of about nclouds
    clouds, of a disk of the given absolute flux and number of density
    traits.
    """
    if clouds_['type'] == 'fixed_flux':
        return clouds_ | dict(cflux=flux / nclouds)
    return clouds_ | dict(nclouds=nclouds // ntraits)


@pytest.mark.parametrize('clouds_', CLOUD_MODES, ids=_mode_id)
def test_each_mode_of_the_clouds_draws_several_density_traits(
        driver, clouds_):
    # An exponential disk, with a harmonic of order 2 of both signs on
    # its rings (of 0.3 of the exponential at each node), and two
    # blobs, the second negative: pools of rings, of a tail and of a
    # whole trait at once (the blobs), of both signs. With a million
    # clouds, the noise of each mode is below the 1.2% at which the
    # smooth disk, of the density at the centres of its voxels, differs
    # from the clouds; a wrong trait or sign gives 10-100%
    component = dict(
        rptraits=[
            dict(type='exponential'), dict(type='nw_harmonic', order=2),
            dict(type='mixture_gauss', nblobs=2)],
        rhtraits=[dict(type='sech2', zmax=8)] * 3)
    properties = dict(
        rpt2_a=0.3 * np.exp(-np.arange(0, 21, 2) / 5), rpt2_p=[40] * 11,
        rht2_s=1, rht3_s=1) | {
        key.replace('rpt_', 'rpt3_'): value for key, value in BLOBS.items()}
    smdisk = evaluate_disk('smdisk', driver.type(), component, properties)
    # (the cube holds flux per km/s, of channels of 10)
    component['clouds'] = sized(
        clouds_, 1_000_000, 10 * np.abs(smdisk).sum(), 3)
    mcdisk = evaluate_disk('mcdisk', driver.type(), component, properties)
    assert relative_difference(mcdisk.sum(0), smdisk.sum(0)) < 0.02


@pytest.mark.parametrize('clouds_', CLOUD_MODES, ids=_mode_id)
def test_a_density_trait_leaves_the_clouds_of_the_others(driver, clouds_):
    # Each density trait has clouds of its own (a fixed number each, or
    # by its flux), of pools after those of the traits before it: a
    # second one, without light, leaves those of the first as they were
    from modelutils import group_plan
    case = _rings_case(driver.type(), clouds_)
    params = dict(
        xpos=0, ypos=0, posa=0, incl=0, rht_s=0.2,
        rpt_a=np.linspace(2, 0.5, 10))
    alone = group_plan([case]).model_h(params)[0]['brightness'].data
    disk = case['galaxy']['components'][0]
    disk['rptraits'] = [disk['rptraits'], dict(type='gauss')]
    disk['rhtraits'] = [disk['rhtraits']] * 2
    both = group_plan([case]).model_h(
        params | dict(rpt2_a=0, rpt2_s=3, rht2_s=0.2))
    np.testing.assert_allclose(
        both[0]['brightness'].data, alone, rtol=1e-5,
        atol=1e-7 * alone.max())


def test_recounted_clouds_fade_in_and_out(driver):
    # The clouds of a flux each are recounted at each evaluation, the
    # last of each pool with the rest of its flux: as the light of the
    # disk grows, step by step, only the last clouds change, by the
    # flux of each step (a whole new cloud would add cflux). Its pools
    # have fluxes of 0.8 to 7.8: each step adds less than cflux to each,
    # and the 20 steps add more to those of a flux above 2.5, which take
    # new clouds
    from modelutils import group_plan
    case = _rings_case(
        driver.type(), dict(type='fixed_flux', cflux=0.0025))
    case['observation']['dtype'] = 'float64'
    plan = group_plan([case])

    def model(scale):
        params = dict(
            xpos=0, ypos=0, posa=0, incl=0, rht_s=0.2,
            rpt_a=np.linspace(1, 0.1, 10) * scale)
        return plan.model_h(params)[0]['brightness'].data

    step = 5e-5
    models = [model(1 + k * step) for k in range(21)]
    flux = models[0].sum() * step
    for first, second in zip(models, models[1:]):
        assert np.abs(second - first).sum() < 1.2 * flux


def test_recounted_clouds_say_which_cflux_draws_the_disk():
    # The kernels draw at most 2^31 - 1 clouds
    from gbkfit.params import ModelEvaluationError
    with pytest.raises(
            ModelEvaluationError, match=r"needs 1\.57e\+11 clouds of cflux "
            r"1e-09; .* give it a cflux of at least 7\.3"):
        evaluate_disk('mcdisk', 'host', dict(
            clouds=dict(type='fixed_flux', cflux=1e-9)))


def test_quasi_random_clouds_have_less_noise(driver):
    # Two realisations (seeds) of the same number of clouds differ by
    # their noise: about 26 times less quasi-random (2e-4 against 5e-3
    # of 400000 clouds)
    noise = {
        sampling: relative_difference(*[
            evaluate_disk(
                'mcdisk', driver.type(),
                clouds(400_000, seed, sampling), NO_TAIL)
            for seed in (0, 1)])
        for sampling in ('quasi', 'random')}
    assert noise['quasi'] < 0.1 * noise['random']
