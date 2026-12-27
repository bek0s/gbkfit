"""
Tests for the making of observations: their options from data, the
checks of their options, and the likelihoods of the observations of a
group (see Likelihoods).
"""

import logging

import astropy.units as u
import numpy as np
import pytest

from gbkfit.config import (
    ConfigError, InputError, config_path, error_location)
from gbkfit.dataset import (
    Data, DatasetPixelBrightness, DatasetPixelMoments, DatasetPixelSpectra)
from gbkfit.grid import SpectralAxis
from gbkfit.instrument import Instrument, LSFGauss
from gbkfit.io import Beam
from gbkfit.model import LinesTracer, galaxy_parser
from gbkfit.objective import (
    FittedNoise, LikelihoodGauss, Likelihoods, UpperLimit)
from gbkfit.observation import (
    ObservationGroup, ObservationPixelBrightness, ObservationPixelMoments,
    ObservationPixelSpectra, observation_parser)


def test_options_from_data():
    # The data give the observation its grid and the orders of its
    # moments, and its spectral axis covers their velocities
    data = DatasetPixelMoments(
        {0: Data(np.ones((8, 20))), 1: Data(np.full((8, 20), 1500.0))},
        step=2, rota=30)
    observation = ObservationPixelMoments.from_data(
        data, spectral=SpectralAxis(step=5, convention='relativistic'))
    assert observation.grid() == data.grid()
    assert observation.orders() == (0, 1)
    assert observation.spectral().rval() == 1500


def test_options_given_with_data_serve_only_without_data(caplog):
    # The options that the data give, given too, are those of the
    # observation without data (e.g. one that renders galaxies on its
    # own grid, and is fitted to data of any grid): with data, those of
    # the data, with a line in the log
    data = DatasetPixelMoments(
        {0: Data(np.ones((8, 20))), 1: Data(np.full((8, 20), 1500.0))},
        step=2)
    spectral = SpectralAxis(step=5, convention='relativistic')
    of_data = ObservationPixelMoments.from_data(data, spectral=spectral)
    with caplog.at_level(logging.INFO, 'gbkfit.observation.observation'):
        for given in (dict(size=(28, 28), step=1, orders=(0, 1, 2)),
                      dict(step=0.5)):
            observation = ObservationPixelMoments.from_data(
                data, spectral=spectral, **given)
            assert observation.grid() == of_data.grid()
            assert observation.keys() == of_data.keys()
    assert caplog.text.count("those given are used only without data") == 2
    with pytest.raises(ValueError, match="needed without data"):
        ObservationPixelMoments(spectral)


@pytest.mark.parametrize('given, path, message', [
    # A field of 10 arcsec, on that of the data, or 0.01 deg from it
    (dict(size=(10, 10), rval=(34.3401, -5.15)), None, None),
    (dict(size=(10, 10), rval=(34.35, -5.15)), 'rval',
     "35.9 arcsec from the data, another field"),
    (dict(rval=(34.48, -5.23)), 'rval',
     "9.64 arcmin from the data, another field"),
    (dict(rval=(0, 0)), None, None),
    # The rest of another line; Halpha in air and in vacuum are one
    (dict(spectral=SpectralAxis(rest='1.51446 um')), 'spectral.rest',
     "1.51446 um, but the data are at 0.656461 um, another line"),
    (dict(spectral=SpectralAxis(rest='6562.8 Angstrom')), None, None),
    (dict(spectral=SpectralAxis()), None, None)])
def test_an_observation_of_another_field_or_line_is_warned_of(
        caplog, given, path, message):
    # Its PSF and LSF were used for a galaxy 10 arcmin away, seen in
    # another band, without a word
    data = DatasetPixelSpectra(
        Data(np.zeros((5, 10, 10))), rval=(34.34, -5.15),
        spectral=SpectralAxis(rest='6564.61 Angstrom'))
    options = dict(size=(10, 10)) | given
    with caplog.at_level(logging.WARNING):
        ObservationPixelSpectra.from_data(data, **options)
    warnings = [
        record.getMessage() for record in caplog.records
        if 'the data' in record.getMessage()]
    if path is None:
        assert not warnings
    else:
        (warning,) = warnings
        assert warning == (
            f"{path}: {message} · check its PSF and LSF, or leave "
            f"{'its place' if path == 'rval' else 'it'} out")


@pytest.mark.parametrize('dataset_class, observation_class, shape', [
    ('DatasetPixelSpectra', 'ObservationPixelSpectra', (10, 4, 4)),
    ('DatasetSlitSpectra', 'ObservationSlitSpectra', (10, 4))])
def test_spectra_keep_the_convention_of_their_data(
        dataset_class, observation_class, shape):
    # Spectra on an axis of log velocities (WAVE-LOG) make an
    # observation of their grid, its convention included
    import gbkfit.dataset
    import gbkfit.observation
    data = getattr(gbkfit.dataset, dataset_class)(
        Data(np.zeros(shape)),
        spectral=SpectralAxis(convention='log', rest='6564.61 Angstrom'))
    observation = getattr(gbkfit.observation, observation_class).from_data(
        data)
    assert observation.grid() == data.grid()
    assert observation.grid().coords.spectral.convention == 'log'


def moments_group(names=('maps',), data=True):
    """
    A group of a disk and observations of moment maps of it of the given
    names, made for data or not, and the data of each (or None).
    """
    from gbkfit.model import galaxy_parser
    galaxy = galaxy_parser.load(dict(components=[dict(
        type='line_thin_disk', rnodes=[0, 1, 2],
        rptraits=dict(type='exponential'),
        vptraits=dict(type='arctan', direction='tan'),
        dptraits=dict(type='uniform'))]))
    dataset = DatasetPixelMoments(
        {0: Data(np.ones((8, 20))), 1: Data(np.full((8, 20), 1500.0))})
    maps = ObservationPixelMoments.from_data(
        dataset, spectral=SpectralAxis(step=5, convention='relativistic'))
    # Without data, of the options the data gave
    observations = [
        ObservationPixelMoments(
            maps.spectral(), size=maps.size(), orders=maps.orders(),
            name=name)
        for name in names]
    group = ObservationGroup(galaxy, [
        observation.for_data(dataset) if data else observation
        for observation in observations])
    return group, [dataset if data else None for _ in names]


def test_a_model_that_can_have_missing_values_needs_their_residual():
    # A velocity map: the model has no velocity where its flux is below
    # the mask cutoff, and the residual there is the user's choice; the
    # default likelihood has none
    group, datasets = moments_group()
    with pytest.raises(ValueError, match="missing_residual: "):
        Likelihoods(group, datasets)
    Likelihoods(group, datasets, LikelihoodGauss(missing_residual=3))
    # Without data, only a likelihood given is checked: e.g. that of
    # the fit that a setup of mock data prepares
    group, _ = moments_group(data=False)
    assert Likelihoods(group).observations() == ()
    with pytest.raises(ValueError, match="missing_residual: "):
        Likelihoods(group, likelihoods=LikelihoodGauss())


SPECTRAL = dict(size=10, step=10, rest='4 um')


@pytest.mark.parametrize('config, parts', [
    (dict(type='pixel_brightness', size=[8, 8]), ('psf',)),
    (dict(type='pixel_spectra', size=[8, 8], spectral=SPECTRAL),
     ('psf', 'lsf')),
    # An LSF changes neither the flux nor the mean velocity
    (dict(type='pixel_moments', size=[8, 8], spectral=SPECTRAL,
          orders=[0, 1]), ('psf',)),
    (dict(type='pixel_moments', size=[8, 8], spectral=SPECTRAL,
          orders=[0, 1, 2]), ('psf', 'lsf')),
    # Without a slit mask, the PSF along the trace is the LSF
    (dict(type='slitless_spectra', size=[8, 8], spectral=SPECTRAL,
          trace=dict(type='polynomial', wave='4 um', dx=[0, 100])),
     ('psf',))])
def test_the_parts_that_blur_a_model_are_of_its_kind(config, parts):
    assert observation_parser.load(config).blurring_parts() == parts


def test_the_options_of_a_kind_are_checked():
    with pytest.raises(ValueError, match="flux_floor: must be at least 0 and less than 1"):
        ObservationPixelMoments(
            size=(8, 8), flux_floor=1,
            spectral=SpectralAxis(convention='relativistic'))
    # An image takes the instrument of an image, without an LSF: in
    # Python as in configurations
    with pytest.raises(
            TypeError, match="instrument: must be of type ImageInstrument"):
        ObservationPixelBrightness(
            size=(8, 8),
            instrument=Instrument(lsf=LSFGauss(10 * u.km / u.s)))
    with pytest.raises(ConfigError, match="instrument: unknown options: 'lsf'"):
        observation_parser.load(dict(
            type='pixel_brightness', size=8,
            instrument=dict(lsf=dict(type='gauss', sigma='10 km/s'))))


def test_grid_options_take_one_value_or_one_for_each_axis():
    # (audit 2026-10-31 #52) In Python as in configurations: a value for
    # both axes on the sky, or one for each; more (e.g. for the channels
    # of a cube) are an error that names the option
    observation = ObservationPixelBrightness(size=8, step=0.5)
    assert observation.size() == (8, 8)
    assert observation.step() == (0.5, 0.5)
    with pytest.raises(
            ValueError, match="size: must be a list of 2 values"):
        ObservationPixelBrightness(size=(8, 8, 10))
    with pytest.raises(
            ConfigError, match="size: must be a list of 2 values"):
        observation_parser.load(
            dict(type='pixel_brightness', size=[8, 8, 10]))


def test_observations_need_their_type():
    info = dict(size=[4, 4])
    with pytest.raises(
            ConfigError,
            match="type: required; the types are: .*'pixel_brightness'"):
        observation_parser.load(info)
    observation = observation_parser.load(info | dict(type='pixel_brightness'))
    assert observation_parser.dump(observation)['type'] == 'pixel_brightness'


def test_instrument_warnings_have_the_path_of_the_configuration(caplog):
    # The instrument is checked when the observation is made, so its
    # warnings have the path of the observation
    with config_path('observations'):
        observation_parser.load([dict(
            type='pixel_spectra',
            size=[4, 4],
            spectral=dict(size=4, convention='relativistic'),
            smooth_weights=True)])
    assert "observations[0] [pixel_spectra]: smooth_weights is true" \
        in caplog.text


@pytest.mark.parametrize('dtype', ['float16', 'int32', 'complex'])
def test_dtypes_without_kernels_are_errors(dtype):
    # They failed later, in the native code
    dataset = Data(np.ones((8, 8)))
    from gbkfit.dataset import DatasetPixelBrightness
    with pytest.raises(ValueError, match="dtype: must be one of 'float32', 'float64'"):
        ObservationPixelBrightness.from_data(
            DatasetPixelBrightness(dataset), dtype=dtype)


def test_ffts_are_float64_by_default_and_not_less_precise_than_models():
    assert ObservationPixelBrightness(size=(8, 8)).fft_dtype() == np.float64
    with pytest.raises(ValueError, match=r"fft_dtype \(float32\) is less"):
        ObservationPixelBrightness(
            size=(8, 8), dtype='float64', fft_dtype='float32')


def brightness(unit=None, spatial_correlation=None):
    """An image of 8 x 8 pixels of 1 and errors 1, in the given unit."""
    from gbkfit.dataset import DatasetPixelBrightness
    return DatasetPixelBrightness(Data(
        np.ones((8, 8)), error=np.ones((8, 8)), unit=unit,
        spatial_correlation=spatial_correlation))


def test_the_data_choose_the_dtype_unless_it_is_given():
    # float64 for data of correlated noise, float32 otherwise: a copy of
    # other data chooses again, and dumps keep only a given dtype (the
    # copy kept the first choice, and dumps fixed it: audit 2026-11-11)
    from gbkfit.instrument import PSFGauss
    correlated = brightness(spatial_correlation=PSFGauss(1.0))
    chosen = ObservationPixelBrightness(size=(8, 8))
    assert chosen.dtype() == np.float32
    assert 'dtype' not in chosen.dump()
    assert chosen.for_data(correlated).dtype() == np.float64
    given = ObservationPixelBrightness(size=(8, 8), dtype='float32')
    assert given.for_data(correlated).dtype() == np.float32
    assert given.dump()['dtype'] == 'float32'


def image_group(*names, data=(True,)):
    """
    A group of a disk and images of it of the given names (one without a
    name by default), each made for data (in Jy) or not, and the data of
    each (or None).
    """
    from gbkfit.model import galaxy_parser
    galaxy = galaxy_parser.load(dict(components=[dict(
        type='continuum_thin_disk', rnodes=[0, 1, 2],
        rptraits=dict(type='exponential'))]))
    dataset = brightness('Jy')
    names = names or (None,) * len(data)
    observations = [
        ObservationPixelBrightness(size=(8, 8), name=name) for name in names]
    group = ObservationGroup([galaxy], [
        observation.for_data(dataset) if with_data else observation
        for observation, with_data in zip(observations, data, strict=True)])
    return group, [dataset if with_data else None for with_data in data]


def test_the_parameters_of_likelihoods_have_the_units_of_their_data():
    # The parameters of a fitted noise are in the units of the data
    # (see Likelihood.param_units): those of a group with data of
    # another unit are in it (it kept the old: audit 2026-11-11), and
    # not those of the group, whose models do not read them
    group, datasets = image_group('obs')
    likelihoods = Likelihoods(group, datasets, LikelihoodGauss(
        fitted_noise=dict(brightness=FittedNoise(jitter=True))))
    jitter = 'obs_noise_jitter_brightness'
    assert jitter not in group.pdescs()
    assert likelihoods.pdescs()[jitter].unit() == u.Jy
    other_data = brightness('mJy')
    other = likelihoods.with_datasets(
        group.for_datasets({0: other_data}), [other_data])
    assert other.pdescs()[jitter].unit() == u.mJy
    assert other.of(0).noise_params('brightness') == (None, jitter)


def test_likelihoods_take_the_data_of_the_only_observation_alone():
    group, [dataset] = image_group('a')
    assert Likelihoods(group, dataset).datasets() \
        == Likelihoods(group, [dataset]).datasets()
    group, [dataset, _] = image_group('a', 'b', data=(True, True))
    with pytest.raises(ValueError, match="2 observations, and there are 1"):
        Likelihoods(group, dataset)


def test_a_group_with_other_data_is_a_copy_of_the_same_parameters():
    # A copy shares what the group made of each observation, and its
    # parameters, which the data do not change; the observations it
    # gives no data keep theirs
    group, _ = image_group('a', 'b', data=(True, False))
    copied = group.for_datasets({0: brightness('mJy')})
    assert copied.seen_by(0) is group.seen_by(0)
    assert copied.pdescs() == group.pdescs()
    assert copied.observations()[1] is group.observations()[1]
    assert copied.observations()[0].model_unit('brightness')[0] == u.mJy
    with pytest.raises(ValueError, match="no observations \\[2\\]"):
        group.for_datasets({2: brightness()})


def test_likelihoods_are_one_for_all_or_by_observation_name():
    # One for every observation; by name, the Gaussian for those left
    # out; the parameters are named after their observations
    fitted = LikelihoodGauss(
        weights=2.0, fitted_noise=dict(brightness=FittedNoise(jitter=True)))
    group, datasets = image_group('a', 'b', 'c', data=(True, True, False))
    one = Likelihoods(group, datasets, fitted)
    assert one.observations() == (0, 1)
    assert set(one.pdescs()) == {
        'a_noise_jitter_brightness', 'b_noise_jitter_brightness'}
    assert one.given() is fitted
    by_name = Likelihoods(group, datasets, dict(b=fitted))
    assert by_name.of(0).weight('brightness') == 1.0
    assert by_name.of(1).weight('brightness') == 2.0
    assert set(by_name.pdescs()) == {'b_noise_jitter_brightness'}
    with pytest.raises(KeyError):
        by_name.of(2)
    # A likelihood of an observation without data is checked against
    # its items, for the fit it prepares, and compares nothing
    assert Likelihoods(
        group, datasets, dict(c=fitted)).observations() == (0, 1)
    with pytest.raises(ValueError, match=r"does not have: \['spectra'\]"):
        Likelihoods(group, datasets, dict(c=LikelihoodGauss(
            weights=dict(spectra=2))))


@pytest.mark.parametrize('names, data, given, message', [
    (('a', 'b'), (True, True), dict(d=LikelihoodGauss()),
     r"names unknown observations \['d'\]; those with names are \['a', "
     r"'b'\]"),
    ((None, None), (True, True), dict(observation0=LikelihoodGauss()),
     r"observations \[0, 1\] have no name: name them, or give one value "
     r"for all"),
    ((None, None), (False, False), dict(observation0=LikelihoodGauss()),
     r"unknown observations \['observation0'\]; those with names are"),
    ((None,), (True,), LikelihoodGauss(fitted_noise=dict(
        brightness=FittedNoise(jitter=True))),
     "^a likelihood with parameters"),
    # (which observation it is of, among several)
    (('a',), (True,), LikelihoodGauss(upper_limits=dict(
        bright=UpperLimit(limit=0.1, error=0.1))),
     "^the options of the likelihood name data items"),
    (('a', 'b'), (True, False), LikelihoodGauss(upper_limits=dict(
        bright=UpperLimit(limit=0.1, error=0.1))),
     "observation 'a': the options of the likelihood name data items"),
])
def test_likelihoods_are_checked_against_their_observations(
        names, data, given, message):
    # By name, each observation with data needs a name: the label of
    # one without, its position, would change with the order
    with pytest.raises(ValueError, match=message):
        Likelihoods(*image_group(*names, data=data), given)


def test_the_names_of_observations_are_unique_and_optional():
    group, _ = image_group('a', None, data=(False, False))
    assert [o.name() for o in group.observations()] == ['a', None]
    with pytest.raises(ValueError, match=r"unique; repeated: \['a'\]"):
        image_group('a', 'a', data=(False, False))


def test_the_errors_of_likelihoods_by_name_are_at_their_names():
    with pytest.raises(ValueError) as info, config_path('likelihoods'):
        Likelihoods(*image_group('a', 'b', data=(True, True)), dict(
            b=LikelihoodGauss(weights=dict(moment1=2))))
    assert info.value.config_path == ['likelihoods', 'b']


def test_likelihoods_have_parameters_of_names_of_their_own():
    # The parameters of a likelihood must not be those of the group:
    # e.g. of a component of the name of the observation
    from gbkfit.model import galaxy_parser
    from gbkfit.objective import LikelihoodUser
    likelihood = LikelihoodUser(lambda *args: 0.0, 'log_likelihood', ['s'])
    assert set(Likelihoods(*image_group('a'), likelihood).pdescs()) == {
        'a_s'}
    galaxy = galaxy_parser.load(dict(components=[dict(
        type='continuum_thin_disk', name='disk', rnodes=[0, 1, 2],
        rptraits=dict(type='exponential'))]))
    dataset = brightness()
    group = ObservationGroup(galaxy, ObservationPixelBrightness.from_data(
        dataset, name='disk'))
    clash = LikelihoodUser(lambda *args: 0.0, 'log_likelihood', ['rpt_a'])
    with pytest.raises(ValueError, match=r"names of parameters of the group:"
                                         r" \['disk_rpt_a'\]"):
        Likelihoods(group, [dataset], clash)


def test_options_by_observation_are_one_for_all_or_by_name():
    group, _ = image_group('a', 'b', 'c', data=(True, False, False))
    assert group.per_observation(5, 'noise') == {0: 5, 1: 5, 2: 5}
    assert group.per_observation(
        dict(a=1, b=2), 'noise', [0, 1]) == {0: 1, 1: 2}
    assert group.per_observation(
        dict(b=2), 'scheme', [1], complete=False) == {1: 2}
    with pytest.raises(ValueError, match=r"these have none: \['c'\]"):
        group.per_observation(dict(a=1, b=2), 'noise')
    unnamed, _ = image_group(data=(True, False))
    assert unnamed.per_observation(5, 'noise') == {0: 5, 1: 5}
    with pytest.raises(ValueError, match=r"observations \[0, 1\] have no"):
        unnamed.per_observation({}, 'noise')


@pytest.mark.parametrize('options, message', [
    (dict(weights=dict(moment2=2)), r"does not have: \['moment2'\]"),
    (dict(upper_limits=dict(momnet0=UpperLimit(limit=1, error=0.1))),
     r"does not have: \['momnet0'\]")])
def test_likelihoods_name_items_of_their_observation(options, message):
    # A typo in the name of an item of the options of a likelihood would
    # leave the option out without a word
    with pytest.raises(ValueError, match=message):
        Likelihoods(*moments_group(), LikelihoodGauss(
            missing_residual=3, **options))


def test_residuals_of_upper_limits_are_not_linear_in_the_model():
    # So that no elements of the model are solved from them
    from gbkfit.dataset import DatasetPixelSpectra
    data = DatasetPixelSpectra(
        Data(np.ones((10, 4, 4))),
        spectral=SpectralAxis(convention='relativistic'))
    likelihood = LikelihoodGauss(
        upper_limits=dict(spectra=UpperLimit(limit=0.1, error=0.05)))
    for form in (likelihood.linear_form, likelihood.pointwise_form):
        assert "has an upper limit" in form(['spectra'], data)
        assert "has an upper limit" in form(['spectra'], None)


def test_the_psf_must_be_the_beam_of_data_of_a_beam(caplog):
    # Data of a beam (of a radio interferometer) are smoothed by it, a
    # Gaussian: a PSF of another shape or size is warned of; a beam for
    # each channel of a cube is that of the PSF at each, or one of them
    from gbkfit.dataset import DatasetPixelSpectra
    from gbkfit.instrument import PSFGauss, PSFMoffat, SpectralTable
    from gbkfit.io import Beam
    from gbkfit.observation import ObservationPixelSpectra
    hi = 1420.405752 * u.MHz
    spectral = SpectralAxis(size=3, step=10, rval=0, rest=hi)

    def warnings(psf, beam):
        caplog.clear()
        data = DatasetPixelSpectra(
            Data(np.zeros((3, 4, 4)), unit='Jy/beam', beam=beam),
            spectral=SpectralAxis(step=10, rval=0, rest=hi))
        ObservationPixelSpectra.from_data(
            data, size=(4, 4), spectral=spectral,
            instrument=Instrument(psf=psf))
        return caplog.text
    beam = Beam(6.0, 3.0, 30.0)
    assert warnings(PSFGauss.from_beam(6.0, 3.0, 30.0), beam) == ""
    assert warnings(PSFGauss.from_fwhm(6.0, 0.5, 210.0), beam) == ""
    assert "the PSF of the instrument is the beam 6 x 3 arcsec at 40" \
        in warnings(PSFGauss.from_beam(6.0, 3.0, 40.0), beam)
    assert "of type 'moffat', not a Gaussian" in warnings(
        PSFMoffat.from_fwhm(6.0, 2.5, 0.5, 30.0), beam)
    assert "is none (a point)" in warnings(None, beam)
    # Of a cube of CASA: a beam at the frequency of each channel
    frequencies = [1420.4, 1420.36, 1420.31] * u.MHz
    beams = Beam(
        np.array([6.0, 6.1, 6.2]), np.full(3, 3.0), np.full(3, 30.0),
        frequencies)
    varying = PSFGauss.varying(
        bmaj=SpectralTable(frequencies, [6.0, 6.1, 6.2]), bmin=3.0,
        bpa=30.0)
    assert warnings(varying, beams) == ""
    text = warnings(PSFGauss.from_beam(6.0, 3.0, 30.0), beams)
    assert "another at 2 of their 3 channels: e.g. at 1420.36 MHz" in text
    assert "have one beam, 6 x 3 arcsec at 30 deg, but the PSF of the " \
        "instrument varies" in warnings(varying, beam)


def test_an_observation_is_made_for_data_where_the_data_win(caplog):
    # Its options that data give are theirs: the grid and the unit,
    # with a line in the log for those given; it keeps no data, its dump
    # has neither those options nor the data, and the observation alone
    # stays as it was
    observation = ObservationPixelBrightness(
        size=(4, 4), step=2, unit='Jy', name='image')
    data = brightness('mJy')
    with caplog.at_level(logging.INFO, 'gbkfit.observation.observation'):
        made = ObservationPixelBrightness.from_data(
            data, size=(4, 4), step=2, unit='Jy', name='image')
    assert "data give the options ['size', 'step', 'unit']" in caplog.text
    assert made.grid() == data.grid()
    assert made.data_properties() is not None
    assert made.model_unit('brightness')[0] == u.mJy
    dumped = made.dump()
    assert not {'size', 'step', 'unit', 'dataset'} & set(dumped)
    assert dumped['name'] == 'image'
    assert observation.data_properties() is None
    assert observation.size() == (4, 4)
    # Made again, the copy for other data; of the observation alone,
    # the same; neither logs, of options it has, not given
    caplog.clear()
    with caplog.at_level(logging.INFO, 'gbkfit.observation.observation'):
        again = made.for_data(brightness('Jy'))
        alone = observation.for_data(data)
    assert caplog.text == ""
    assert again.model_unit('brightness')[0] == u.Jy
    assert alone.dump() == dumped and alone.grid() == data.grid()


def test_the_moments_of_a_model_have_their_unit_without_data():
    # As the models give them, to write them with it; moment 0 that of
    # the light, which they do not know
    spectral = SpectralAxis(size=20, step=10, convention='radio')
    maps = ObservationPixelMoments(
        spectral, size=(4, 4), step=1, orders=[0, 1, 2, 3])
    assert [maps.model_unit(key)[0] for key in maps.keys()] == [
        None, u.km / u.s, u.km / u.s, (u.km / u.s) ** 3]
    assert maps.output(np.zeros((4, 4)), maps.model_unit('moment1')[0]).unit \
        == u.km / u.s
    series = ObservationPixelMoments(
        spectral, size=(4, 4), step=1, method='gauss_hermite')
    assert series.model_unit('h3')[0] == u.dimensionless_unscaled


def joint(units, beams, component=None, scaled=()):
    """
    The group of a disk (with options) and an image in each of the units
    and of each beam (None: none), those of the indices scaled with a
    flux scale.
    """
    disk = dict(
        type='line_thin_disk', name='gas', loose=False, tilted=False,
        rnodes=[0, 1, 2], rptraits=dict(type='exponential')) | (
            component or {})
    observations = []
    for i, (unit, beam) in enumerate(zip(units, beams)):
        data = DatasetPixelBrightness(Data(
            np.ones((4, 4)), unit=unit,
            beam=None if beam is None else Beam(beam, beam)), step=i + 1)
        observations.append(ObservationPixelBrightness.from_data(
            data, name=f'o{i}', tracer=LinesTracer(),
            flux_scale='one' if i in scaled else None))
    return ObservationGroup(
        galaxy_parser.load(dict(components=[disk])), observations)


@pytest.mark.parametrize('units, beams, gap', [
    # 1 Jy/beam is brighter of a small beam (6.3 times, in a trial)
    (['Jy km/s beam-1'] * 2, [30, 12], '6.2 times as bright'),
    (['Jy km/s beam-1', 'mJy km/s beam-1'], [12, 12],
     '0.001 times as bright'),
    # Of a pixel, of pixels of 1 and 2 arcsec
    (['Jy km/s pix-1'] * 2, [None] * 2, '0.25 times as bright'),
    (['Jy km/s beam-1', 'K km/s'], [12, 12], 'not the same light')])
def test_light_without_a_unit_is_the_same_in_the_data_that_share_it(
        units, beams, gap):
    # Its density was that of each: the same number, another light
    with pytest.raises(InputError, match=(
            f"not given, and 1 is {gap} in 'o1' as in 'o0'")) as error:
        joint(units, beams)
    assert error_location(error.value)[0] == [
        'galaxies', 0, 'components', 0, 'unit']
    # With a unit, or a flux scale of either, it is one light
    joint(units, beams, dict(unit='Jy km/s arcsec-2', lines=['hi21']))
    joint(units, beams, scaled=[0])
    joint(units, beams, scaled=[1])


def test_light_without_a_unit_can_be_shared_by_data_that_are_alike():
    joint(['Jy km/s beam-1'] * 2, [12, 12.2])
    joint(['K km/s'] * 2, [30, 12])
    # Of no unit, nothing is known
    joint([None, 'K km/s'], [None, 12])


def test_an_observation_without_its_grid_needs_data():
    # Its configuration can leave out what data give, for a setup that
    # makes it for data; alone, it needs them
    with pytest.raises(ValueError, match="size: needed without data"):
        observation_parser.load(dict(type='pixel_brightness'))
    made = observation_parser.load(
        dict(type='pixel_brightness'), dataset=brightness())
    assert made.size() == (8, 8)


def test_the_sampling_of_data_is_copied_as_options(tmp_path):
    # The options of an observation of its kind that data give, as a
    # configuration: of moment maps, the grid and the orders, but not
    # the channels of the cube, which the data complete; of regions in
    # bins, the bins, in a file of the prefix, if given
    from gbkfit.dataset import DatasetRegionSpectra, RegionsBins
    from gbkfit.observation import ObservationRegionSpectra
    maps = DatasetPixelMoments(
        {0: Data(np.ones((8, 20))), 1: Data(np.full((8, 20), 1500.0))},
        step=2)
    options = ObservationPixelMoments.data_options(maps)
    assert options == dict(
        size=[20, 8], step=[2, 2], rpix=[9.5, 3.5], rval=[0, 0], rota=0,
        orders=[0, 1])
    observation = observation_parser.load(dict(
        type='pixel_moments',
        spectral=dict(step=5, convention='relativistic')) | options)
    assert observation.grid() == maps.grid()
    regions = DatasetRegionSpectra(
        Data(np.ones((5, 3))), RegionsBins(np.array([[0, 1], [2, 2]])),
        SpectralAxis(size=5, step=10, convention='relativistic'))
    # Without a prefix, the bins, which need a file, are left out
    assert set(ObservationRegionSpectra.data_options(regions)) == {
        'spectral'}
    options = ObservationRegionSpectra.data_options(
        regions, prefix=str(tmp_path / 'copy_'))
    assert options['regions']['file'] == str(tmp_path / 'copy_bins.fits')
    assert options['spectral'] == dict(
        size=5, step=10.0, rpix=2.0, rval=0.0, convention='relativistic')
    observation = observation_parser.load(
        dict(type='region_spectra') | options)
    assert observation.regions() == regions.regions()
    with pytest.raises(ValueError, match="data of pixel moments"):
        ObservationPixelBrightness.data_options(maps)


def test_a_copy_of_data_of_another_grid_does_not_share_its_plan():
    # The data win: a copy of other data of another grid has a plan of
    # its own; of the same grid, it shares it
    from gbkfit.dataset import DatasetPixelBrightness
    group, _ = image_group('image')
    observation = group.observations()[0]
    other = DatasetPixelBrightness(Data(np.ones((6, 8))))
    seen = group.seen_by(0)
    assert observation.same_plan(
        observation.for_data(brightness('Jy')), seen)
    assert not observation.same_plan(observation.for_data(other), seen)


@pytest.mark.parametrize('moved', [(0,), (1,), (0, 1)])
def test_data_from_elsewhere_on_the_sky_move_the_frames_of_a_group(moved):
    # As in a new group of the observations made for them: the centres
    # are from the origin of the first observation, and the others see
    # the galaxies moved by where it is in their frames
    from gbkfit.dataset import DatasetPixelBrightness
    group, _ = image_group('a', 'b', data=(False, False))
    params = dict.fromkeys(group.pdescs(), 0.0)
    datasets = {
        i: DatasetPixelBrightness(
            Data(np.ones((6, 8))), rval=(0.001 * (i + 1), 0.002))
        for i in moved}
    copied = group.for_datasets(datasets)
    new = ObservationGroup(group.galaxies(), copied.observations())
    assert copied.sky_origin() == new.sky_origin()
    for i in range(2):
        assert copied.frame_shifts(i, params) == new.frame_shifts(i, params)
    assert copied.frame_shifts(1, params) != group.frame_shifts(1, params)
    # The plan is one of the new frames
    plan = group.plan().for_datasets(datasets)
    assert plan.group().sky_origin() == new.sky_origin()


def test_a_group_takes_no_data_that_change_its_parameters():
    # Data of more spectra have a flux scale of more elements
    from gbkfit.dataset import DatasetSlitSpectra
    from gbkfit.model import galaxy_parser
    from gbkfit.observation import ObservationSlitSpectra

    def spectra(nrows):
        return DatasetSlitSpectra(
            Data(np.ones((10, nrows))),
            spectral=SpectralAxis(convention='relativistic', step=20))
    galaxy = galaxy_parser.load(dict(components=[dict(
        type='line_thin_disk', rnodes=[0, 1, 2],
        rptraits=dict(type='exponential'),
        vptraits=dict(type='uniform', direction='tan'),
        dptraits=dict(type='uniform'))]))
    group = ObservationGroup(galaxy, ObservationSlitSpectra.from_data(
        spectra(4), slit_width=1, flux_scale='per_spectrum', name='slit'))
    assert group.for_datasets({0: spectra(4)}).pdescs() == group.pdescs()
    with pytest.raises(ValueError, match="slit change its parameters"):
        group.for_datasets({0: spectra(6)})


def test_oversampling_has_a_value_for_each_axis_of_each_kind():
    # The annotation of each kind: one value for each axis of its data,
    # those on the sky and its spectral axis, of at least 1
    import annotated_types
    from gbkfit.config import option_types
    from gbkfit.observation.sky import base
    # The kinds of configurations, not their bases, e.g. of regions;
    # each once (region moments derive from two bases)
    kinds = [
        cls for cls in dict.fromkeys(_subclasses(base.ObservationSky))
        if 'type' in vars(cls) and 'oversampling' in option_types(
            cls.__init__)]
    assert len(kinds) == 8
    for cls in kinds:
        type_ = option_types(cls.__init__)['oversampling']
        [lengths] = [
            x for x in type_.__metadata__
            if isinstance(x, annotated_types.Len)]
        naxes = 2 if cls.spectral_axis is None else cls.spectral_axis + 1
        assert lengths.min_length == lengths.max_length == naxes, cls


def _subclasses(cls):
    for sub in cls.__subclasses__():
        yield sub
        yield from _subclasses(sub)


def test_a_wrong_oversampling_is_a_problem_of_its_option():
    from gbkfit.observation import ObservationPixelSpectra
    with pytest.raises(ValueError, match=(
            r"oversampling: must be a list of 3 values; it is "
            r"\[2, 2\]")):
        ObservationPixelSpectra(
            size=4, spectral=SpectralAxis(size=5, step=10, convention='radio'),
            oversampling=[2, 2])


def band_disk(name, **options):
    """A thin disk that emits in a band, of a name."""
    return dict(
        type='continuum_thin_disk', name=name, loose=False, tilted=False,
        rnodes=[0, 1, 2], rptraits=dict(type='exponential')) | options


def seen_group(seen, names=('a', 'b'), observation=None):
    """
    A group of galaxies of the given names, each of a disk and a bulge
    (thin disks in a band), and an image of them (or the given
    observation), which sees what seen says.
    """
    from gbkfit.model import galaxy_parser
    galaxies = [
        galaxy_parser.load(dict(
            name=name, components=[band_disk('disk'), band_disk('bulge')]))
        for name in names]
    return ObservationGroup(
        galaxies, [observation or ObservationPixelBrightness(size=(8, 8))],
        seen=[seen])


def test_an_observation_sees_what_its_group_chooses():
    # Everything by default; or galaxies (whole) and components (alone
    # of their galaxies), in the order of the galaxies
    assert seen_group(None).seen_by(0).components == (None, None)
    seen = seen_group(['b', 'a.bulge']).seen_by(0)
    assert seen.labels == ('a', 'b')
    assert seen.components == ((1,), None)
    assert seen_group(['b']).seen_galaxies(0) == (1,)
    # Of one galaxy, the components alone too, or qualified
    assert seen_group('bulge', ['a']).seen_by(0).components == ((1,),)
    assert seen_group(['a.disk'], ['a']).seen_by(0).components == ((0,),)


@pytest.mark.parametrize('seen, message', [
    ([], "at least one galaxy or component"),
    (['a', 'a'], r"the names repeat: \['a'\]"),
    (['c'], r"there are no galaxies or components \['c'\]"),
    # Of several galaxies, components are 'galaxy.component'
    (['disk'], r"there are no galaxies or components \['disk'\]"),
    (['a', 'a.disk'], "named whole and by its components")])
def test_what_an_observation_sees_is_checked(seen, message):
    with pytest.raises(ValueError, match=message):
        seen_group(seen)


def test_a_name_alone_is_what_the_one_observation_sees():
    # Not its letters, as if each were what an observation sees
    from gbkfit.model import galaxy_parser
    galaxies = [
        galaxy_parser.load(dict(name=name, components=[band_disk('disk')]))
        for name in ('a', 'b')]
    group = ObservationGroup(
        galaxies, ObservationPixelBrightness(size=(8, 8)), seen='b')
    assert group.seen_galaxies(0) == (1,)


def test_a_component_chosen_must_emit_what_the_observation_sees():
    # An image sees light in bands; a cube of lines without the
    # continuum does not see them
    cube = observation_parser.load(dict(
        type='pixel_spectra', size=[4, 4],
        spectral=dict(size=5, step=10, convention='radio')))
    with pytest.raises(ValueError, match="does not see it"):
        seen_group(['a.disk'], observation=cube)


def test_a_profile_is_of_one_whole_galaxy():
    from gbkfit.observation import ObservationProfile
    profile = ObservationProfile(['density_disk'], [1, 2] * u.arcsec)
    with pytest.raises(ValueError, match="a profile is of one galaxy"):
        seen_group(None, observation=profile)
    with pytest.raises(ValueError, match="a profile is of a whole galaxy"):
        seen_group(['a.disk'], observation=profile)
    seen_group(['a'], observation=profile)
