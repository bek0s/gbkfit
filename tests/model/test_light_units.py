"""
Tests of the physical units of the light of models, seen by observations
of data in their units.
"""

import astropy.units as u
import numpy as np
import pytest

from gbkfit.dataset import Data, DatasetPixelSpectra
from gbkfit.io import Beam
from gbkfit.grid import SpectralAxis
from gbkfit.instrument import Instrument, PSFGauss
from gbkfit.model import galaxy_parser
from gbkfit.observation import (
    ObservationGroup, ObservationPixelBrightness, ObservationPixelSpectra)
from gbkfit.params import ParamSpace


HI = 1420.405751768 * u.MHz
BEAM = Beam(66, 53.7)
SIZE = (24, 24, 41)
STEP = (10, 10, 10)
PARAMS = dict(
    xpos=0, ypos=0, posa=30, incl=60, vsys=470, rpt_a=1, rpt_s=40, vpt_rt=40,
    vpt_vt=150, dpt_a=15)


def disk(unit=None, lines=('hi21',), thick=False):
    """A disk of HI (with the given unit of its light, if any)."""
    emission = dict(lines=list(lines))
    if unit is not None:
        emission.update(unit=unit)
    density = dict(rptraits=dict(type='exponential'))
    if thick:
        density.update(rhtraits=dict(type='sech2', zmax=30))
    return dict(
        type='line_thick_disk' if thick else 'line_thin_disk',
        rnodes=list(range(0, 121, 20)), **density,
        vptraits=dict(type='arctan', direction='tan'),
        dptraits=dict(type='uniform'),
        **emission)


def model(
        driver, components, data_unit=None, beam=BEAM, params=PARAMS,
        redshift=None, psf=None, unit=None):
    """
    The model of the spectra of a galaxy of the given components (and
    redshift, if any), seen in data of the given unit (none: without
    data) through the PSF, if given, in the given unit without data, if
    any.
    """
    cube = dict(
        size=SIZE[:2], step=STEP[:2], rval=(0, 0), spectral=SpectralAxis(
            size=SIZE[2], step=STEP[2], rval=470, rest=HI))
    data = None
    if data_unit is not None:
        data = DatasetPixelSpectra(
            Data(np.zeros(SIZE[::-1]), unit=data_unit, beam=beam),
            step=STEP[:2], rval=(0, 0),
            spectral=SpectralAxis(step=STEP[2], rval=470, rest=HI))
    galaxy = dict(components=components)
    if redshift is not None:
        galaxy.update(redshift=redshift)
    options = cube | dict(instrument=Instrument(psf=psf), unit=unit)
    observation = ObservationPixelSpectra(**options) if data is None \
        else ObservationPixelSpectra.from_data(data, **options)
    group = ObservationGroup([galaxy_parser.load(galaxy)], [observation])
    plan = group.plan(driver)
    space = ParamSpace.from_properties(group.pdescs(), params)
    return plan.model_h(space.evaluate())[0]['spectra'].data


def per_kelvin(vsys):
    """
    Return Jy/beam per K at the frequency of HI at a systemic velocity.
    """
    frequency = HI * (1 - vsys / 299792.458)
    return ((1 * u.K).to(u.Jy / u.sr, u.brightness_temperature(frequency))
            * BEAM.area() * u.arcsec ** 2).to_value(u.Jy)


def test_one_hi_disk_in_any_unit_of_data(driver):
    # A disk of HI of 1 Msun/pc^2 at its centre, without a unit (in the
    # unit of the data), and in Msun/pc^2 seen in K and in Jy/beam: N_HI
    # = 1.823e18 cm^-2 per K km/s of the galaxy, its brightness
    # temperature dimmed by 1 / (1 + z) = 1 - vsys / c, and each of its
    # km/s spanning 1 - vsys / c km/s of the radio axis; K to Jy/beam by
    # Rayleigh-Jeans at the frequency of the line at the systemic
    # velocity, in the beam
    plain = model(driver, disk(), 'K')
    kelvin = model(driver, disk('Msun/pc2'), 'K')
    jansky = model(driver, disk('Msun/pc2'), 'Jy/beam')
    column = (1 * u.Msun / u.pc ** 2 / (1.00794 * u.u)).to_value(u.cm ** -2)
    assert_same(
        kelvin, plain * column / 1.823e18 * (1 - 470 / 299792.458) ** 2)
    assert_same(jansky, kelvin * per_kelvin(470))


def test_self_absorption_saturates_at_a_temperature(driver):
    # With a unit, S is a brightness temperature as the galaxy emits it,
    # whatever the unit of the data: the light of each channel is S (1 -
    # exp(-I / S)) in K as the galaxy emits it, I that without
    # self-absorption, and the data see it dimmed by 1 / (1 + z) (and in
    # Jy/beam, that times Jy/beam per K)
    params = PARAMS | dict(rht_s=5)
    gas = disk('K km/s', thick=True)
    thin = model(driver, [gas], 'K', params=params)
    one_plus_z = 1 / (1 - 470 / 299792.458)
    source = one_plus_z * thin.max() / 3
    gas |= dict(self_absorption=dict(
        coefficients=dict(hi21=dict(type='uniform'))))
    params |= dict(op_hi21_a=1 / source)
    kelvin = model(driver, [gas], 'K', None, params)
    jansky = model(driver, [gas], 'Jy/beam', BEAM, params)
    assert_same(
        kelvin, source / one_plus_z * -np.expm1(-one_plus_z * thin / source))
    assert_same(jansky, kelvin * per_kelvin(470))
    assert kelvin.sum() < 0.8 * thin.sum()


def assert_same(actual, desired):
    """Assert that two models are one, to the precision of float32."""
    np.testing.assert_allclose(
        actual, desired, rtol=1e-5, atol=1e-6 * np.abs(desired).max())


@pytest.mark.parametrize('data_unit, beam, message', [
    ('Jy/beam', None, "have no beam"),
    (None, None, "without data of light .* is in the unit of the comp"),
])
def test_the_units_of_model_and_data_must_go_together(
        driver, data_unit, beam, message):
    components = [
        disk('Msun/pc2') | dict(name='hi'),
        disk('K km/s', ['co10']) | dict(name='co')]
    if data_unit is not None:
        components = components[:1]
    with pytest.raises(ValueError, match=message):
        model(driver, components, data_unit, beam)


def test_a_line_without_a_name_has_no_unit_with_a_redshift(driver):
    # Its unit needs the frequency at which the galaxy emits it; with a
    # redshift, the rest of the axis may be that of the line as emitted
    # or as observed (its dimming then off by 1 + z or more), which
    # named lines do not leave open
    unnamed = {
        key: value for key, value in disk('K km/s').items()
        if key != 'lines'}
    with pytest.raises(ValueError, match="a line without a name"):
        model(driver, [unnamed], 'K', redshift=0.02)
    # (a named line is fine; at this redshift it is off the axis)
    model(driver, [disk('K km/s')], 'K', redshift=0.02)


def test_a_continuum_with_a_unit_needs_the_redshift_where_seen(driver):
    # Images see it dimmed by the redshift: that of the galaxy, which it
    # must give when the component has no systemic velocity; only the
    # observations that see it need it (not e.g. a cube of the gas)
    stars = dict(
        type='continuum_thin_disk', name='stars',
        rnodes=list(range(0, 121, 20)), rptraits=dict(type='exponential'),
        unit='Jy/arcsec2')
    gas = {key: value for key, value in stars.items() if key != 'unit'} \
        | dict(type='line_thin_disk', name='gas',
               vptraits=dict(type='arctan', direction='tan'),
               dptraits=dict(type='uniform'))
    galaxy = galaxy_parser.load(dict(components=[stars, gas]))
    image = ObservationPixelBrightness(size=(8, 8))
    with pytest.raises(ValueError, match="give the galaxy its redshift"):
        ObservationGroup([galaxy], [image]).plan(driver)
    cube = ObservationPixelSpectra(
        size=(8, 8), spectral=SpectralAxis(size=4, convention='radio'))
    ObservationGroup([galaxy], [cube]).plan(driver)
    galaxy = galaxy_parser.load(dict(components=[stars], redshift=0))
    assert galaxy.dump()['redshift'] == 0
    ObservationGroup([galaxy], [image]).plan(driver)


def test_a_model_without_data_is_in_its_unit(driver):
    # Jy/beam of the beam of its PSF, as data of that unit and beam;
    # with data, theirs (the data win)
    components = [disk('K km/s')]
    psf = PSFGauss.from_beam(BEAM.bmaj, BEAM.bmin, BEAM.bpa)
    in_data = model(driver, components, 'Jy/beam', psf=psf)
    np.testing.assert_allclose(
        model(driver, components, psf=psf, unit='Jy/beam'), in_data,
        rtol=1e-12)
    np.testing.assert_allclose(
        model(driver, components, 'Jy/beam', psf=psf, unit='K'), in_data,
        rtol=1e-12)
    with pytest.raises(ValueError, match="which has none"):
        model(driver, components, unit='Jy/beam')
