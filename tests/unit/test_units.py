"""Tests for the physical units of data and models (gbkfit.units)."""

import warnings

import astropy.units as u
import numpy as np
import pytest

from gbkfit.grid import Coords, Grid, SpectralCoords
from gbkfit.model import component_parser
from gbkfit.model.components._units import (
    BandFactors, DataUnit, LineFactors, line_factors, mass_per_unit)
from gbkfit.model.components.lines import Band
from gbkfit.observation.sky._data_units import flux_per_area
from gbkfit.units import (
    format_quantity, format_unit, parse_quantity, parse_unit, spatial_unit)


# Real units, which must read as these: the BUNIT of the survey data
# that gbkfit is tested on, the units of its configurations and tests,
# and the examples of the FITS standard (4.0, section 4.3.1)
REAL_UNITS = [
    # Survey data (KMOS3D, LVHIS, MUSE, PHANGS, WALLABY, MaNGA)
    ('1e-17 W/m^2/um', 1e-17 * u.W / u.m ** 2 / u.um),
    ('km/s', u.km / u.s),
    ('km.s-1', u.km / u.s),
    ('K', u.K),
    ('K.km.s-1', u.K * u.km / u.s),
    ('Hz', u.Hz),
    ('Jy/beam', u.Jy / u.beam),
    ('Jy/beam*Hz', u.Jy * u.Hz / u.beam),
    ('arcsec', u.arcsec),
    ('arcsec^2', u.arcsec ** 2),
    ('10**(-20)*erg/s/cm**2/Angstrom',
     1e-20 * u.erg / u.s / u.cm ** 2 / u.AA),
    ('(10**(-20)*erg/s/cm**2/Angstrom)**2',
     (1e-20 * u.erg / u.s / u.cm ** 2 / u.AA) ** 2),
    # Configurations and tests of gbkfit
    ('deg', u.deg), ('kpc', u.kpc), ('Mpc', u.Mpc), ('Gyr', u.Gyr),
    ('rad', u.rad), ('millisecond', u.ms), ('MHz', u.MHz),
    ('Jy', u.Jy), ('', u.dimensionless_unscaled), ('%', u.percent),
    ('Angstrom', u.AA), ('m/s', u.m / u.s), ('km / s', u.km / u.s),
    ('km s-1', u.km / u.s), ('K km/s', u.K * u.km / u.s),
    ('Jy/beam km/s', u.Jy * u.km / u.beam / u.s),
    ('MJy/sr', u.MJy / u.sr), ('Jy/arcsec2', u.Jy / u.arcsec ** 2),
    ('uJy/arcsec2', u.uJy / u.arcsec ** 2),
    ('mJy/arcsec2', u.mJy / u.arcsec ** 2),
    ('Jy km/s/arcsec2', u.Jy * u.km / u.s / u.arcsec ** 2),
    ('Msun/pc2', u.Msun / u.pc ** 2), ('kpc2', u.kpc ** 2),
    ('m3/s3', u.m ** 3 / u.s ** 3), ('cm-2', u.cm ** -2),
    ('cm2 / g', u.cm ** 2 / u.g), ('km / (s arcsec)', u.km / u.s / u.arcsec),
    ('1 / arcsec', 1 / u.arcsec), ('ct', u.ct),
    ('erg/s/cm2/arcsec2', u.erg / u.s / u.cm ** 2 / u.arcsec ** 2),
    ('1e-17 erg/s', 1e-17 * u.erg / u.s),
    ('1e-17 erg/s/cm2/arcsec2',
     1e-17 * u.erg / u.s / u.cm ** 2 / u.arcsec ** 2),
    ('1e-20 erg/s/cm2/Angstrom/arcsec2',
     1e-20 * u.erg / u.s / u.cm ** 2 / u.AA / u.arcsec ** 2),
    ('1e-10 m / s2', 1e-10 * u.m / u.s ** 2), ('30 Jy', 30 * u.Jy),
    ('dex', u.dex), ('dex(solMass)', u.dex(u.Msun)),
    ('dex(solMass / kpc2)', u.dex(u.Msun / u.kpc ** 2)),
    ('dex(solMass / kpc3)', u.dex(u.Msun / u.kpc ** 3)),
    ('mag(ct/s)', u.mag(u.ct / u.s)),
    # Nothing is corrected: S is the siemens, A the ampere, B the byte
    ('S', u.S), ('erg/s/cm2/A', u.erg / u.s / u.cm ** 2 / u.A),
    ('B', u.byte),
    # The FITS standard: powers, and multipliers
    ('m**(2)', u.m ** 2), ('m**+2', u.m ** 2), ('m+2', u.m ** 2),
    ('m2', u.m ** 2), ('m^2', u.m ** 2), ('m^(+2)', u.m ** 2),
    ('m**-3', u.m ** -3), ('m-3', u.m ** -3), ('m^(-3)', u.m ** -3),
    ('/m3', u.m ** -3), ('m(1.5)', u.m ** 1.5), ('m^(1.5)', u.m ** 1.5),
    ('m**(1.5)', u.m ** 1.5), ('m(3/2)', u.m ** 1.5),
    ('m**(3/2)', u.m ** 1.5), ('m^(3/2)', u.m ** 1.5),
    ('10**(-17) erg', 1e-17 * u.erg), ('10^-17 erg', 1e-17 * u.erg),
    ('10-17 erg', 1e-17 * u.erg), ('10+3 m', 1e3 * u.m),
]

# Real units that are not units, which must be refused: the survey data
# that need the option unit, and mistakes that are easy to make
NOT_UNITS = [
    'JY/BEAM', 'JY/BEAM.KM/S', 'JY/BEAM.km/s', 'KM/S', 'METR/SEC',
    'JY/B*M/S', 'Jy/Beam', '1E-17 erg/s/cm^2/Angstrom/spaxel',
    '1E-17 erg/s/cm^2/ang/spaxel', '(km/s)^{-2}', 'ang',
    'nanomaggies/pixel', 'Num. exposures', 'Relative flux',
    'km per s', 'erg/s/cm2/banana', 'log(Hz)', 'm1.5',
    'Jy/beam, km/s', 'km,s',
]


def test_a_number_with_a_decimal_point_is_read_as_astropy_reads_it():
    assert parse_unit('1.E-17 erg/s') == u.Unit(1e-17 * u.erg / u.s)
    assert parse_unit('.5 Jy') == u.Unit(0.5 * u.Jy)
    # A '.' after a power still multiplies
    assert parse_unit('W/m**2.Hz') == u.W * u.Hz / u.m ** 2
    assert parse_unit('erg/s-1.cm-2') == u.erg * u.s / u.cm ** 2
    assert parse_unit('10. (km/s)2') == u.Unit(10 * u.km ** 2 / u.s ** 2)


def test_a_power_after_brackets_is_one_of_the_fits_standard():
    assert parse_unit('(km/s)(1.5)') == (u.km / u.s) ** 1.5
    assert parse_unit('(km/s)**-2') == (u.km / u.s) ** -2
    # A decimal power only in brackets
    for text in ('(km/s)1.5', '(km/s)**.5', '(km/s)1e3'):
        with pytest.raises(ValueError, match="is not a valid unit"):
            parse_unit(text)


@pytest.mark.parametrize('text, unit', REAL_UNITS)
def test_real_units_are_read(text, unit):
    assert parse_unit(text) == u.Unit(unit)


@pytest.mark.parametrize('text', NOT_UNITS)
def test_real_texts_that_are_not_units_are_refused(text):
    with pytest.raises(ValueError, match="is not a valid unit"):
        parse_unit(text)


@pytest.mark.parametrize('text, unit', [
    ('Jy/beam', u.Jy / u.beam),
    # astropy alone reads these as Jy / (beam km s)
    ('Jy/beam km/s', u.Jy * u.km / u.s / u.beam),
    ('Jy/beam.km/s', u.Jy * u.km / u.s / u.beam),
    ('Jy/beam*km/s', u.Jy * u.km / u.s / u.beam),
    # A '.' after a digit separates terms too, as one after a letter
    ('W/m2.Hz', u.W * u.Hz / u.m ** 2),
    # Spaces around a '/' do not separate terms
    ('Jy/beam km / s', u.Jy * u.km / u.s / u.beam),
    ('Jy / beam km/s', u.Jy * u.km / u.s / u.beam),
    ('Jy beam-1 km s-1', u.Jy * u.km / u.s / u.beam),
    ('K km/s', u.K * u.km / u.s),
    ('K.km.s-1', u.K * u.km / u.s),
    ('MJy/sr', u.MJy / u.sr),
    ('10**(-20)*erg/s/cm**2/Angstrom',
     1e-20 * u.erg / u.s / u.cm ** 2 / u.Angstrom),
    ('1E-17 erg/s/cm^2/Angstrom/pix',
     1e-17 * u.erg / u.s / u.cm ** 2 / u.Angstrom / u.pix),
    ('1.5e-17 erg/s/cm2/arcsec2',
     1.5e-17 * u.erg / u.s / u.cm ** 2 / u.arcsec ** 2),
    ('Msun/pc2', u.Msun / u.pc ** 2),
    ('M_sun/pc2', u.Msun / u.pc ** 2),
    ('electron/s', u.electron / u.s),
    ('ct/s', u.ct / u.s),
    ('adu', u.adu),
    # A text that starts with a '/', as the FITS standard allows ('/m3')
    ('/s', 1 / u.s),
    # As format_unit writes a dimensionless unit
    ('', u.dimensionless_unscaled),
    # astropy's own forms, with spaces around a '/' and brackets
    ('Jy / beam', u.Jy / u.beam),
    ('Jy km / (beam s)', u.Jy * u.km / u.s / u.beam),
    ('MJy / sr', u.MJy / u.sr),
    # Brackets, at any depth, with a power or not (astropy alone reads
    # the first as Jy / (beam km pix s), and refuses the second)
    ('Jy/(beam pix) km/s', u.Jy * u.km / (u.beam * u.pix * u.s)),
    ('(Jy/beam) (km/s)', u.Jy * u.km / (u.beam * u.s)),
    ('erg/(s (cm (arcsec)2))', u.erg / (u.s * u.cm * u.arcsec ** 2)),
    ('(km/s)2', u.km ** 2 / u.s ** 2),
    ('(km/s)**2', u.km ** 2 / u.s ** 2),
    ('(km/s)^(-2)', u.s ** 2 / u.km ** 2),
    ('(m2)^(1/2)', u.m),
    # Names followed by brackets (powers, or a function), read by
    # astropy
    ('m(3/2)', u.m ** 1.5),
    ('m**(-2)', u.m ** -2),
    ('Hz^(1/2)', u.Hz ** 0.5),
    ('10**(-17) erg/s', 1e-17 * u.erg / u.s),
    ('sqrt(Hz)', u.Hz ** 0.5)])
def test_units_of_fits_are_read_as_they_are_meant(text, unit):
    parsed = parse_unit(text)
    assert parsed.is_equivalent(unit)
    assert (1 * parsed).to_value(unit) == pytest.approx(1, rel=1e-12)
    # A unit written by format_unit reads back as itself
    assert parse_unit(format_unit(parsed)) == parsed


def test_what_is_not_a_unit_is_an_error():
    for text in (
            'banana', 'Jy/', 'Jy//beam', 'Jy..km', 'Jy *', '.', '*',
            '(Jy', 'Jy)', ')Jy(', '()', '(km/s)**', '(km/s)x',
            '(km/s)^(1/0)'):
        with pytest.raises(ValueError, match="is not a valid unit"):
            parse_unit(text)
    # Names are not corrected: these are not the names of units, in the
    # case that the FITS standard gives them
    for text in (
            'JY/BEAM', 'Jy/Beam', 'KM/S', 'METR/SEC', 'JY/B*M/S',
            'ELECTRONS/S', '1E-17 erg/s/cm^2/ang/spaxel', '(km/s)^{-2}'):
        with pytest.raises(ValueError, match="is not a valid unit"):
            parse_unit(text)


def test_names_followed_by_brackets_are_read_by_astropy():
    # The functions of astropy, which format_unit writes without a '/',
    # but not those of the FITS standard that astropy refuses
    assert parse_unit('dex(solMass)') == u.dex(u.Msun)
    assert parse_unit('mag(ct/s)') == u.mag(u.ct / u.s)
    unit = u.dex(u.Msun / u.kpc ** 2)
    assert format_unit(unit) == 'dex(solMass kpc-2)'
    assert parse_unit(format_unit(unit)) == unit
    with pytest.raises(ValueError, match="is not a valid unit"):
        parse_unit('log(Hz)')


def test_a_number_only_comes_first():
    # It scales the whole unit
    assert parse_unit('30 Jy') == u.Unit(30 * u.Jy)
    assert parse_unit('1e-17 erg/s') == u.Unit(1e-17 * u.erg / u.s)
    for text in ('Jy 30', 'erg/s 1e-17', 'Jy (30)'):
        with pytest.raises(ValueError, match="is not a valid unit"):
            parse_unit(text)


def test_names_are_read_as_the_units_they_name():
    # Nothing is corrected: S is the siemens, A the ampere and B the
    # byte
    assert parse_unit('S') == u.S
    assert parse_unit('erg/s/cm2/A') == u.erg / u.s / u.cm ** 2 / u.A
    assert parse_unit('B') == u.byte


def test_a_unit_that_is_refused_raises_no_warnings():
    # astropy warns of several '/' when it reads the text as a whole
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with pytest.raises(ValueError, match="is not a valid unit"):
            parse_unit('erg/s/cm2/banana')
    assert not caught


def test_units_of_several_slashes_are_read_without_warnings():
    # Silencing astropy's warning would change the warnings of every
    # thread
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert parse_unit('erg/s/cm2/arcsec2') == (
            u.erg / u.s / u.cm ** 2 / u.arcsec ** 2)


def test_a_power_that_is_not_an_integer_is_written_in_brackets():
    # The FITS standard does not allow 'Hz0.5', and 'mag(0.5)' would be
    # read as a function
    unit = u.Hz ** 0.5 / u.m ** (1 / 3)
    assert format_unit(unit) == 'Hz**(0.5) m**(-1/3)'
    assert parse_unit(format_unit(unit)) == unit
    assert parse_unit(format_unit(u.mag ** 0.5)) == u.mag ** 0.5


def test_units_are_written_as_both_parse_unit_and_astropy_read_them():
    # Each term with its power, and no '/'
    units = (
        u.Jy * u.km / u.beam / u.s, u.Hz ** 0.5 / u.m ** (1 / 3),
        u.Msun / u.pc ** 2, u.percent, u.dimensionless_unscaled,
        1e-17 * u.erg / u.s / u.cm ** 2 / u.Angstrom,
        u.dex(u.Msun / u.kpc ** 2), u.dex(u.one), u.mag(u.one))
    for unit in units:
        unit = u.Unit(unit)
        text = format_unit(unit)
        assert parse_unit(text) == unit, text
        assert u.Unit(text) == unit, text


def test_a_quantity_is_a_number_and_a_unit():
    assert parse_quantity('6562.8 Angstrom') == 6562.8 * u.AA
    assert parse_quantity('6562.8\tAngstrom') == 6562.8 * u.AA
    assert parse_quantity(format_quantity(1.2 * u.um)) == 1.2 * u.um
    with pytest.raises(ValueError, match="not a number and a unit"):
        parse_quantity('Angstrom')


@pytest.mark.parametrize('text, spatial', [
    ('Jy/beam', u.beam),
    ('Jy.m/(beam.s)', u.beam),
    ('Jy/pixel', u.pix),
    ('1E-17 erg/s/cm^2/Angstrom/pix', u.pix),
    ('MJy/sr', u.sr),
    ('1e-17 erg/s/cm2/arcsec2', u.sr),
    ('Jy deg-2', u.sr),
    ('R', u.sr),
    ('Jy km/s', u.dimensionless_unscaled)])
def test_what_light_is_per(text, spatial):
    assert spatial_unit(parse_unit(text)) == spatial


def test_light_per_anything_else_is_an_error():
    # Per an angle, not a solid angle; times a beam, a pixel or an
    # area; per a beam squared; per two things
    for text in ('Jy/arcsec', 'Jy beam', 'Jy pix', 'Jy arcsec2', 'Jy/beam2',
                 'Jy/beam/arcsec2', 'Jy/beam/pix'):
        with pytest.raises(ValueError, match="is not light per beam"):
            spatial_unit(parse_unit(text))
    for text in ('mag(AB)', 'mag', 'mag/arcsec2', 'dB(mW)', 'dex'):
        with pytest.raises(ValueError, match="is a logarithm"):
            spatial_unit(parse_unit(text))


def test_the_argument_of_a_function_is_read_by_the_fits_standard():
    assert parse_unit('mag(Jy/beam km/s)') == u.mag(
        u.Jy * u.km / u.beam / u.s)
    assert parse_unit('sqrt(Jy/beam km/s)') == (
        u.Jy * u.km / u.beam / u.s) ** 0.5
    # A name and brackets that are not a function: a unit and its power
    assert parse_unit('m(3/2)') == u.m ** 1.5


def test_an_invalid_unit_says_why():
    for text, reason in (
            ('(Jy', "a '\\(' has no '\\)'"), ('Jy/', 'has no operand'),
            ('Jy 30', "the number in '30' is not first"),
            ('Jy/beam 2km', "the number in '2km' is not first"),
            ('Jy/Beam', "astropy reads no unit 'Beam'"),
            ('km,s', 'as a structure of units'),
            ('mag(AB)/arcsec2', 'can only be the whole unit'),
            ('(dex(1))2', 'takes no power'),
            ('(km/s)1.5', "the power '1.5' is neither an integer")):
        with pytest.raises(ValueError, match=reason):
            parse_unit(text)


def emission(info):
    """
    The light of a point of the given type and options of its role.
    """
    return component_parser.load(info).light()


@pytest.mark.parametrize('info', [
    dict(type='line_point', unit='1e-17 erg/s/cm2/arcsec2'),
    dict(type='line_point', lines=['halpha', 'nii6583'],
         unit='Jy km/s/arcsec2'),
    dict(type='line_point', unit='K km/s'),
    dict(type='line_point', lines=['hi21'], unit='Msun/pc2'),
    dict(type='continuum_point', unit='MJy/sr'),
    dict(type='continuum_point', unit='1e-20 erg/s/cm2/Angstrom/arcsec2')])
def test_emission_takes_the_units_of_its_kind(info):
    loaded = component_parser.load(dict(info))
    assert loaded.light().unit() == parse_unit(info['unit'])
    assert emission(loaded.dump()).unit() == loaded.light().unit()


@pytest.mark.parametrize('info, message', [
    (dict(type='line_point', unit='Jy/beam km/s'), "not \\(a unit per beam"),
    (dict(type='line_point', unit='km/s'), "is not"),
    (dict(type='line_point', unit='Msun/pc2'), "one of HI only"),
    (dict(type='line_point', lines=['halpha'], unit='cm-2'),
     "one of HI only"),
    (dict(type='continuum_point', unit='K km/s'), "is not")])
def test_emission_refuses_units_of_other_kinds(info, message):
    with pytest.raises(ValueError, match=message):
        emission(info)


def test_a_line_has_one_unit_in_a_galaxy():
    # hi21 beside halpha, in a component of the unit of halpha
    from gbkfit.model import galaxy_parser
    disk = dict(type='line_thin_disk', rnodes=[0, 1, 2],
                rptraits=dict(type='exponential'),
                vptraits=dict(type='arctan', direction='tan'),
                dptraits=dict(type='uniform'))
    with pytest.raises(ValueError, match="the line 'hi21' has the unit"):
        galaxy_parser.load(dict(components=[
            disk | dict(name='hi', lines=['hi21'], unit='Msun/pc2'),
            disk | dict(
                name='ionised', lines=['halpha', 'hi21'], unit='K km/s')]))


# The beam of the HI data of NGC 1313 (LVHIS) and pixels of 0.2 arcsec
# (arcsec^2), the rests of HI and Halpha, and the speed of light (km/s)
BEAM = np.pi / (4 * np.log(2)) * 66 * 53.7
PIXEL = 0.04
HI = 1420.405751768 * u.MHz
HALPHA = 6564.61 * u.Angstrom
C = 299792.458


def doppler(vsys):
    """
    The 1 + z of a systemic velocity (relativistic; see LinePlacement).
    """
    return np.sqrt((1 + vsys / C) / (1 - vsys / C))


def factors(
        source, target, rest=HI, lines=(1.0,), redshift=0.0, convention=None,
        **options):
    """
    Return the factors of the lines of the given 1 + z on the axis
    (see Lines.factors) of a component of the source unit, of a galaxy
    at the redshift, in data of the target unit, on an axis of the rest
    and the convention.
    """
    spectral = Grid((11,), Coords(
        (10,), (5,), (0,), 0, SpectralCoords(rest, None, convention)), 0)
    lines = np.array(lines, dtype=float)
    # The frequency at which the galaxy emits each line: 1 + redshift
    # times that of the line on the axis, the rest frequency of the axis
    # over its 1 + z
    frequencies = None
    if rest is not None:
        frequencies = rest.to_value(u.Hz, u.spectral()) / lines \
            * (1 + redshift)
    data = DataUnit(parse_unit(target), PIXEL, **options)
    return LineFactors(parse_unit(source), data, lines, spectral, frequencies)


def test_hi_mass_is_its_moment_0_by_the_textbook():
    # N_HI = 1.105e24 S / (bmaj bmin) cm^-2 for S in Jy/beam km/s, and
    # 1.249e20 H atoms per cm^2 in 1 Msun/pc^2: the factor computed by
    # hand for NGC 1313 (to 0.1%, the rounding of those constants) at
    # the rest frequency, which the textbook takes; at a systemic
    # velocity, the brightness temperature is that at the frequency of
    # the line there, and the data see the HI dimmed by (1 + z)^-3 (1 +
    # z that of vsys), its km/s spanning 1 - u / c = 1 / (1 + z) km/s of
    # the radio axis (u the radio velocity of the line): (1 + z)^-4 in
    # all (as M_HI = 2.356e5 D_L^2 int S du, u of the axis)
    hi = factors('Msun/pc2', 'Jy/beam km/s', beam=BEAM, integrated=True)
    for vsys in (0, 470, 5000):
        assert hi(vsys) == pytest.approx(
            1.249e20 * 66 * 53.7 / 1.105e24 * doppler(vsys) ** -4, rel=1e-3)


def test_light_per_frequency_or_wavelength_is_per_km_s_of_the_axis():
    # The model holds light per km/s of the axis: an optical line of
    # energy is c / lambda_rest km/s per Angstrom of the axis
    # (lambda_rest of the axis, at any velocity), times the area of a
    # spaxel; and on an axis of radio velocities, nu_rest / c Hz per
    # km/s; the energy is dimmed by (1 + z)^-4, 1 + z that of vsys on
    # both axes
    halpha = factors(
        '1e-17 erg/s/cm2/arcsec2', '1e-20 erg/s/cm2/Angstrom', HALPHA)
    hi = factors('1e-17 erg/s/cm2/arcsec2', 'Jy/arcsec2')
    for vsys in (0, 50000):
        assert halpha(vsys) == pytest.approx(
            1e-17 * PIXEL / 1e-20 * C / 6564.61 / doppler(vsys) ** 4,
            rel=1e-12)
        assert hi(vsys) == pytest.approx(
            1e-17 * 1e-3 / 1e-26 * C / 1420.405751768e6 * doppler(vsys) ** -4,
            rel=1e-12)


def test_the_temperature_of_a_line_at_its_frequency():
    # K km/s per channel is K dimmed by 1 / (1 + z), 1 + z that of vsys,
    # times the km/s of the radio axis that a km/s of the galaxy spans
    # at the line (1 - u / c = 1 / (1 + z)), also for a line of another
    # rest (k = 1.02, which spans k / (1 + z)); in Jy/beam, the
    # intensity at the rest frequency dimmed by (1 + z)^-3
    assert factors('K km/s', 'K')(470) == pytest.approx(
        doppler(470) ** -2, rel=1e-12)
    assert factors('K km/s', 'K', lines=[1 / 1.02])(470) \
        == pytest.approx(1.02 * doppler(470) ** -2, rel=1e-12)
    jansky = factors('K km/s', 'Jy/beam', beam=BEAM)
    for vsys in (0, 3000):
        expected = (1 * u.K).to(u.Jy / u.sr, u.brightness_temperature(HI)) \
            * BEAM * u.arcsec ** 2 * doppler(vsys) ** -4
        assert jansky(vsys) == pytest.approx(expected.to_value(u.Jy), rel=1e-9)


@pytest.mark.parametrize('vsys', [0, 3000, 50000])
def test_the_temperature_and_energy_of_a_line_on_relativistic_axes(vsys):
    # A km/s of the galaxy spans 1 - (vsys / c)^2 km/s of an axis of
    # relativistic velocities, which is no power of the frequency of the
    # line: K are dimmed by (1 + z)^-1, and energy by (1 + z)^-4, over
    # the Angstrom of a km/s of the axis (the wavelength of the line,
    # 1 + z times that at rest, over c and the span). The integral of
    # the energy over the axis has no span
    span = 1 - (vsys / C) ** 2
    options = dict(convention='relativistic')
    assert factors('K km/s', 'K', **options)(vsys) == pytest.approx(
        span / doppler(vsys), rel=1e-12)
    halpha = factors(
        '1e-17 erg/s/cm2/arcsec2', '1e-20 erg/s/cm2/Angstrom', HALPHA,
        **options)
    assert halpha(vsys) == pytest.approx(
        1e-17 * PIXEL / 1e-20 * C / 6564.61 * span / doppler(vsys) ** 5,
        rel=1e-12)
    flux = factors(
        '1e-17 erg/s/cm2/arcsec2', '1e-17 erg/s/cm2/arcsec2', HALPHA,
        integrated=True, **options)
    assert flux(vsys) == pytest.approx(doppler(vsys) ** -4, rel=1e-12)


def test_lines_at_a_redshift_by_the_textbook():
    # At z = 1.5, CO 2-1 of 1 K km/s (I_CO, as the galaxy emits it) on
    # an axis of radio velocities at its observed frequency: L' = I_CO
    # area = 3.25e7 S dv nu_obs^-2 D_L^2 (1 + z)^-3 (Solomon & Vanden
    # Bout 2005, ARA&A 43, 677; K km/s pc^2, Jy km/s, GHz, Mpc), and D_L
    # = (1 + z)^2 D_A, so S dv in a beam = I_CO Omega 1e12 nu_obs^2 /
    # (3.25e7 (1 + z)) (to 0.2%: 3.25e7 rounds c^2 / 2k); and Halpha of
    # energy on an axis at its rest (k = 1 + z) is dimmed by (1 + z)^-4
    co = factors(
        'K km/s', 'Jy/beam km/s', 230.538 / 2.5 * u.GHz, redshift=1.5,
        beam=BEAM, integrated=True)
    omega = (BEAM * u.arcsec ** 2).to_value(u.sr)
    assert co(0) == pytest.approx(
        omega * 1e12 * (230.538 / 2.5) ** 2 / (3.25e7 * 2.5), rel=2e-3)
    # On an axis of log velocities, a km/s of the galaxy spans one km/s
    # of the axis, not 2.5: the line is 2.5 times narrower in its km/s,
    # of 1 / 2.5 the light per km/s, the same per Angstrom
    for convention, stretch in (('optical', 2.5), ('log', 1)):
        halpha = factors(
            '1e-17 erg/s/cm2/arcsec2', '1e-20 erg/s/cm2/Angstrom', HALPHA,
            [2.5], redshift=1.5, convention=convention)
        assert halpha(0) == pytest.approx(
            1e-17 * PIXEL / 1e-20 * C / 6564.61 / 2.5 ** 4 * stretch / 2.5,
            rel=1e-12)


def test_the_beam_of_each_channel_at_the_line():
    channels = factors(
        'Jy km/s/arcsec2', 'Jy/beam', beam=np.array([100.0, 200.0]),
        beam_spectral=[0, 100] * u.km / u.s)
    # The beam at the line, at the radio velocity of vsys
    centre = C * (1 - 1 / doppler(50))
    assert channels(50) == pytest.approx(
        (100 + centre) * doppler(50) ** -4, rel=1e-12)


def test_light_with_a_unit_needs_the_rest_of_the_axis():
    # The data see it dimmed by the redshift of each line
    with pytest.raises(ValueError, match="needs its rest"):
        factors('Jy km/s/arcsec2', 'Jy/beam', None, beam=BEAM)


def test_bands_per_beam_and_per_pixel():
    jy = parse_unit('Jy/arcsec2')
    assert BandFactors(
        jy, DataUnit(parse_unit('Jy/beam'), PIXEL, BEAM), None, 0.0)(0) \
        == pytest.approx(BEAM)
    assert BandFactors(
        jy, DataUnit(u.Jy, PIXEL), Band('j', '1.2 um'), 0.0)(0) \
        == pytest.approx(PIXEL)
    with pytest.raises(ValueError, match="needs its band"):
        BandFactors(jy, DataUnit(u.K, PIXEL), None, 0.0)


def test_bands_dimmed_by_the_redshift():
    # Per Hz by (1 + z)^-3, per Angstrom by (1 + z)^-5 (the galaxy emits
    # at (1 + z) times the frequency of the band), 1 + z = (1 +
    # redshift) times that of vsys
    jy, per_a = (parse_unit(unit) for unit in (
        'Jy/arcsec2', '1e-20 erg/s/cm2/Angstrom/arcsec2'))
    band = Band('h', '1.65 um')
    one_plus_z = 2.5 * doppler(3000)
    assert BandFactors(jy, DataUnit(u.Jy, PIXEL), band, 1.5)(3000) \
        == pytest.approx(PIXEL / one_plus_z ** 3, rel=1e-12)
    assert BandFactors(per_a, DataUnit(per_a * u.arcsec ** 2, PIXEL), band,
                       1.5)(3000) \
        == pytest.approx(PIXEL / one_plus_z ** 5, rel=1e-12)


@pytest.mark.parametrize('target, message', [
    (DataUnit(parse_unit('Jy/beam'), PIXEL), "have no beam"),
    (DataUnit(None, PIXEL), "the data have no unit")])
def test_data_must_tell_their_unit_and_beam(target, message):
    with pytest.raises(ValueError, match=message):
        line_factors(
            parse_unit('K km/s'), target, np.ones(1),
            Grid((11,), Coords(
                (10,), (5,), (0,), 0, SpectralCoords(HI)), 0),
            np.array([HI.to_value(u.Hz)]))


def test_regions_are_fluxes():
    assert flux_per_area(u.Jy) == u.Jy / u.arcsec ** 2
    with pytest.raises(ValueError, match="are fluxes"):
        flux_per_area(parse_unit('Jy/beam'))


@pytest.mark.parametrize('info, expected', [
    # HI: its own mass, 1.249e20 H atoms per cm^2 in 1 Msun/pc^2, so
    # 1.823e18 / 1.249e20 Msun/pc^2 per K km/s; others: 1 Msun/pc^2
    (dict(type='line_point', lines=['hi21'], unit='Msun/pc2'), 1e6),
    (dict(type='line_point', lines=['hi21'], unit='K km/s'),
     1.823e18 / 1.249e20 * 1e6),
    (dict(type='line_point', lines=['co10'], unit='K km/s'), 1e6),
    (dict(type='continuum_point', unit='Jy/arcsec2'), 1e6),
    (dict(type='line_point'), None)])
def test_the_mass_of_a_unit_of_light(info, expected):
    # Msun/kpc^2 per unit of the density, for the mass that follows it
    # (to 0.2%: the textbook's 1.249e20 rounds 1.2477e20, of the masses
    # of the Sun and of the H atom today)
    mass = mass_per_unit(emission(info))
    assert mass == (None if expected is None
                    else pytest.approx(expected, rel=2e-3))


def test_data_per_pixel_named_so():
    # E.g. BUNIT Jy/pixel: the light of a pixel, as without the name
    assert factors('Jy km/s/arcsec2', 'Jy/pixel')(470) \
        == pytest.approx(PIXEL * doppler(470) ** -4, rel=1e-12)


# Code review 2026-12 (top-level pass)


def test_a_brightness_temperature_is_light_per_solid_angle():
    # It read as light per nothing, so that data of fluxes took it
    from gbkfit.observation.sky._data_units import flux_per_area
    assert spatial_unit(u.K) == u.sr
    assert spatial_unit(u.K * u.km / u.s) == u.sr
    with pytest.raises(ValueError, match="'K' is not"):
        flux_per_area(u.K)


@pytest.mark.parametrize('text, message', [
    ('(Jy/beam)(km/s)', r"put a space or '\*' before it"),
    ('log(Hz)', r"log10 is dex \(e.g. 'dex\(Hz\)'\)")])
def test_the_messages_of_units_say_how_to_write_them(text, message):
    with pytest.raises(ValueError, match=message):
        parse_unit(text)
