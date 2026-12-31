"""Tests for the front door: configurations set up (gbkfit.setup)."""

import contextlib

import numpy as np
import pytest
from astropy.io import fits

import gbkfit
from gbkfit.config import FORMAT_VERSION, ConfigError, ConfigProblem
import gbkfit.project
from gbkfit import setup
from gbkfit.setup import _config
from gbkfit.objective import Objective


GALAXY = dict(components=[dict(
    type='continuum_thin_disk', loose=False, tilted=False,
    rnodes=dict(max=4, sep=1), rptraits=dict(type='exponential'))])

PARAMS = dict(properties=dict(
    xpos=0, ypos=0, posa=30, incl=50, rpt_a=1,
    rpt_s=dict(value=2, min=1, max=4)))

HOST = dict(type='host')

VERSION = FORMAT_VERSION


def observation(**options):
    """The configuration of an observation of GALAXY, with options."""
    return dict(
        type='pixel_brightness',
        size=[8, 8]) | options


def image(path):
    """Write an image of 8 x 8 zeros, and return its dataset."""
    fits.writeto(path, np.zeros((8, 8)))
    return dict(type='pixel_brightness', data=path.name)


def imaged(name='image', **options):
    """
    The configuration of an observation of GALAXY of a name, without its
    grid (that of the data it is paired with) and with no PSF, with
    options.
    """
    return dict(
        type='pixel_brightness', name=name, instrument=None) | options


def test_the_front_door_is_gbkfit_load():
    assert gbkfit.load is setup.load
    assert gbkfit.Setup is setup.Setup


def test_a_configuration_with_data_sets_up_its_objective(tmp_path):
    # A dictionary: its paths are relative to its section 'root'
    config = dict(
        version=VERSION, root=str(tmp_path), galaxies=[GALAXY],
        observations=[imaged()],
        datasets=[image(tmp_path / 'image.fits')], params=PARAMS)
    with gbkfit.load(config) as loaded:
        evaluation = loaded.evaluate()
        assert evaluation.objective.merits.chi2 > 0
        assert loaded.fitter() is None and loaded.pool() is None
        outputs = loaded.outputs(evaluation, data=True)
        assert {'model', 'residual', 'wresidual', 'data'} <= {
            output.kind for output in outputs.values()}


def test_data_without_errors_are_warned_of_at_their_dataset(tmp_path):
    # Each of their values counts with an error of 1 in their unit,
    # which the chi-square and the uncertainties of a fit then take as
    # their noise (a reduced chi-square of 7e-5 on data of mJy/beam),
    # unless the scale of their noise is fitted; a jitter alone adds to
    # the 1
    data = image(tmp_path / 'image.fits') | dict(unit='Jy/beam')
    config = dict(
        version=VERSION, root=str(tmp_path), galaxies=[GALAXY],
        observations=[imaged()], datasets=[data], params=PARAMS)
    (problem,) = gbkfit.describe(config).problems
    assert (problem.severity, problem.path) == ('warning', ['datasets', 0])
    assert problem.message == (
        "'brightness' has no errors, so each value counts with an error of "
        "1 Jy beam-1: give its errors, or fit the scale of its noise "
        "(fitted_noise of the likelihood)")

    def fitted(**noise):
        name = 'image_noise_' + next(iter(noise)) + '_brightness'
        properties = PARAMS['properties'] | {name: 1}
        return config | dict(
            likelihoods=dict(
                type='gauss', fitted_noise=dict(brightness=noise)),
            params=dict(properties=properties))
    assert not gbkfit.describe(
        fitted(scale=True, scale_min=0.01)).problems
    assert gbkfit.describe(fitted(jitter=True)).problems == (problem,)
    with_errors = config | dict(datasets=[data | dict(error=0.1)])
    assert not gbkfit.describe(with_errors).problems


def test_a_psf_not_given_is_warned_of_at_its_option(tmp_path):
    # A fit without one is of a perfect telescope, whose blur goes into
    # the galaxy. One said to be none is no problem; nor is one of an
    # observation without data, which has no blur to miss
    data = image(tmp_path / 'image.fits') | dict(error=1)

    def problems(**options):
        observed = dict(type='pixel_brightness', name='image') | options
        return gbkfit.describe(dict(
            version=VERSION, root=str(tmp_path), galaxies=[GALAXY],
            observations=[observed], datasets=[data],
            params=PARAMS)).problems
    for options in ({}, dict(instrument={})):
        (problem,) = problems(**options)
        assert problem == ConfigProblem(
            'warning', ['observations', 0, 'instrument', 'psf'],
            "PSF not given: taken as perfect; give it, or none (null)")
    for none in (None, dict(psf=None), dict(psf=dict(type='gauss', fwhm=2))):
        assert not problems(instrument=none)
    assert not gbkfit.describe(dict(
        version=VERSION, galaxies=[GALAXY], observations=[observation()],
        params=PARAMS)).problems


def test_a_zmax_that_cuts_a_disk_is_warned_of_at_its_option(tmp_path):
    # At the starts of the parameters: a layer of a dispersion of 4
    # arcsec, cut at 4; not one of 1
    disk = GALAXY['components'][0] | dict(
        type='continuum_thick_disk', rhtraits=dict(type='gauss', zmax=4))

    def problems(height):
        properties = PARAMS['properties'] | dict(rht_s=height)
        return gbkfit.describe(dict(
            version=VERSION, root=str(tmp_path),
            galaxies=[dict(components=disk)], observations=[observation()],
            params=dict(properties=properties))).problems
    assert not problems(1)
    (problem,) = problems(dict(value=4, min=1, max=9))
    assert problem.severity == 'warning'
    assert problem.path == [
        'galaxies', 0, 'components', 0, 'rhtraits', 0, 'zmax']
    assert problem.message == (
        'the largest height cuts 32% of the density · raise it to 11 arcsec')


def test_the_solves_are_checked_before_any_plan(tmp_path):
    # Describe gives the problems of the solved elements at the
    # parameters, as the objective would raise them; without data there
    # is no objective, and nothing to check, but in a setup of mock
    # data, whose fits compare every observation (they were skipped)
    properties = PARAMS['properties'] | dict(
        rpt_a=dict(solve=dict(type='gauss', mean=1, std=1)))
    # (data with errors: those without have a warning of their own)
    data = image(tmp_path / 'image.fits') | dict(error=1)
    config = dict(
        version=VERSION, root=str(tmp_path), galaxies=[GALAXY],
        observations=[imaged()], datasets=[data],
        params=dict(properties=properties))
    (problem,) = gbkfit.describe(config).problems
    assert problem.path == ['params']
    assert problem.message == (
        "rpt_a cannot be solved: the model is not linear in it; fit it "
        "instead")
    del config['datasets']
    config['observations'] = [observation()]
    assert not gbkfit.describe(config).problems
    config['mock'] = dict(seed=1)
    (mocked,) = gbkfit.describe(config).problems
    assert mocked.message == problem.message


def test_a_setup_in_python_is_that_of_its_configuration(tmp_path):
    # Of the objects of the sections of the configuration: the group of
    # its galaxies and observations, and its parameters
    from gbkfit.dataset import dataset_parser
    from gbkfit.model import galaxy_parser
    from gbkfit.objective import Likelihoods
    from gbkfit.observation import ObservationGroup, observation_parser
    from gbkfit.params import ParamSpace
    data = image(tmp_path / 'image.fits') | dict(
        data=str(tmp_path / 'image.fits'))
    with gbkfit.load(dict(
            version=VERSION, galaxies=[GALAXY], observations=[imaged()],
            datasets=[data], params=PARAMS)) as loaded:
        expected = loaded.evaluate().objective.merits
    dataset = dataset_parser.load(data)
    group = ObservationGroup(
        galaxy_parser.load(GALAXY), observation_parser.load(
            imaged(), dataset=dataset))
    params = ParamSpace.from_properties(group.pdescs(), PARAMS['properties'])
    # To rounding: the host kernels sum in no fixed order
    with gbkfit.Setup(
            group, params, Likelihoods(group, [dataset])) as built:
        assert tuple(built.evaluate().objective.merits) == pytest.approx(
            tuple(expected), rel=1e-12)


def test_a_setup_with_other_data_is_that_of_their_configuration(tmp_path):
    # Data of another size, of other pixels, elsewhere on the sky: the
    # setup is that of the configuration with them, with the fitter,
    # the workers and the options of a bootstrap; the first keeps its
    # own data
    from gbkfit.dataset import dataset_parser
    other = noisy_image(tmp_path / 'other.fits', seed=2, size=(12, 10)) \
        | dict(step=0.8, rpix=[5.5, 4.5], rval=[150, 2])
    config = dict(
        version=VERSION, root=str(tmp_path), galaxies=[GALAXY],
        observations=[imaged()],
        datasets=[noisy_image(tmp_path / 'image.fits')], params=PARAMS,
        fitter=dict(type='scipy.least_squares'),
        workers=dict(type='threads', drivers=[HOST, HOST]),
        bootstrap=dict(nsamples=3, scheme=dict(image=dict(type='gauss'))))
    dataset = dataset_parser.load(
        other | dict(data=str(tmp_path / other['data'])))
    with gbkfit.load(config) as loaded, \
            gbkfit.load(config | dict(datasets=[other])) as expected:
        before = loaded.evaluate().objective.merits.chi2
        with loaded.with_datasets(dataset) as changed:
            assert changed.group().sky_origin() == (150, 2)
            assert changed.evaluate().objective.merits.chi2 \
                == pytest.approx(
                    expected.evaluate().objective.merits.chi2, rel=1e-9)
            assert changed.pool() is not loaded.pool()
            best = changed.fit().best()
            assert best.free == pytest.approx(
                expected.fit().best().free, rel=1e-4)
            assert len(changed.bootstrap(best.elements).samples) == 3
        assert loaded.evaluate().objective.merits.chi2 == pytest.approx(
            before, rel=1e-9)


def test_a_setup_takes_data_and_none_by_observation(tmp_path):
    # In the order of the observations, as the section 'datasets': from
    # none, as a setup of a prediction has it, to one, and back
    from gbkfit.dataset import dataset_parser
    dataset = dataset_parser.load(noisy_image(
        tmp_path / 'image.fits') | dict(data=str(tmp_path / 'image.fits')))
    with gbkfit.load(dict(
            version=VERSION, galaxies=[GALAXY],
            observations=[observation(name='a'), observation(name='b')],
            params=PARAMS)) as loaded:
        assert loaded.objective() is None
        fitted = loaded.with_datasets([None, dataset])
        assert fitted.objective().observations() == (1,)
        assert fitted.with_datasets([None, None]).objective() is None
        # Data of the same pixels: the models are planned once
        assert fitted.group_plan()._plans == loaded.group_plan()._plans
        for datasets in ([dataset], [dataset] * 3):
            with pytest.raises(ValueError, match="2 observations"):
                loaded.with_datasets(datasets)


def test_other_data_are_checked_against_the_bootstrap(tmp_path):
    # As those of a new setup: a bootstrap that draws independent noise
    # takes no data of correlated noise
    from gbkfit.dataset import Data, DatasetPixelBrightness
    from gbkfit.instrument import PSFGauss
    correlated = DatasetPixelBrightness(Data(
        np.zeros((8, 8)), error=np.full((8, 8), 0.1),
        spatial_correlation=PSFGauss(1)))
    with gbkfit.load(dict(
            version=VERSION, root=str(tmp_path), galaxies=[GALAXY],
            observations=[imaged()],
            datasets=[noisy_image(tmp_path / 'image.fits')], params=PARAMS,
            bootstrap=dict(nsamples=3, scheme=dict(type='gauss')))) as loaded:
        with pytest.raises(ValueError, match="is correlated"):
            loaded.with_datasets([correlated])


def test_a_setup_takes_the_parameters_of_its_group():
    from gbkfit.model import galaxy_parser
    from gbkfit.observation import ObservationGroup, observation_parser
    from gbkfit.params import ParamScalarDesc, ParamSpace
    group = ObservationGroup(
        galaxy_parser.load(GALAXY), observation_parser.load(observation()))
    with pytest.raises(ValueError, match="they lack"):
        gbkfit.Setup(group, ParamSpace.from_properties(
            dict(a=ParamScalarDesc()), dict(a=1)))
    params = ParamSpace.from_properties(
        group.pdescs(), PARAMS['properties'], function_names=['vcirc'])
    with pytest.raises(ValueError, match=r"no functions \['vcirc'\]"):
        gbkfit.Setup(group, params)


def test_a_configuration_is_read_later_as_its_texts_were(tmp_path):
    # Of a setup of a project, with the piece it names: both changed
    # since, and the piece then deleted
    study = tmp_path / 'study'
    gbkfit.project.create(str(study))
    piece, filename = study / 'galaxies/disk.yaml', study / 'setups/one.yaml'
    piece.write_text('components: [{type: old}]', encoding='utf-8')
    filename.write_text(
        'galaxies: [disk]\nobservations: []\nparams: {}', encoding='utf-8')
    before = gbkfit.setup.read_config(str(filename))
    texts = gbkfit.setup.config_texts(str(filename))
    assert texts == {str(filename): filename.read_text(encoding='utf-8'),
                     str(piece): piece.read_text(encoding='utf-8')}
    piece.write_text('components: [{type: new}]', encoding='utf-8')
    filename.write_text(
        'galaxies: []\nobservations: []\nparams: {}', encoding='utf-8')
    assert gbkfit.setup.read_config(str(filename)).config != before.config
    piece.unlink()
    after = gbkfit.setup.read_config(str(filename), texts=texts)
    assert (after.config, after.sources) == (before.config, before.sources)


def noisy_image(path, seed=1, size=(8, 8)):
    """
    Write an image of values of noise of errors 0.1, of a size (x, y),
    and return its dataset.
    """
    rng = np.random.default_rng(seed)
    fits.writeto(path, rng.normal(0, 0.1, size[::-1]))
    return dict(type='pixel_brightness', data=path.name, error=0.1)


def test_the_likelihoods_are_one_for_all_or_by_observation_name(tmp_path):
    # Of the section likelihoods: Gaussian by default; one for all; or
    # by observation name, the Gaussian for the others
    observations = [imaged('a'), imaged('b')]
    datasets = [
        noisy_image(tmp_path / 'a.fits', 1),
        noisy_image(tmp_path / 'b.fits', 2)]
    config = dict(
        version=VERSION, root=str(tmp_path), galaxies=[GALAXY],
        observations=observations, datasets=datasets, params=PARAMS)

    def chi2(**sections):
        with gbkfit.load(config | sections) as loaded:
            return loaded.evaluate().objective.data_chi2
    default = chi2()
    assert chi2(likelihoods=dict(type='gauss', weights=2)) == pytest.approx(
        4 * default)
    assert chi2(likelihoods=dict(b=dict(type='gauss', weights=2))) \
        == pytest.approx(default + 3 * chi2(
            observations=[observations[1]], datasets=[datasets[1]]),
            rel=1e-6)
    # A fitted noise of one is a parameter, named after it, of the
    # data's unit
    with gbkfit.load(config | dict(
            likelihoods=dict(a=dict(type='gauss', fitted_noise=dict(
                brightness=dict(scale=True, scale_min=0.1)))),
            params=dict(properties=PARAMS['properties'] | dict(
                a_noise_scale_brightness=2)))) as loaded:
        assert set(loaded.likelihoods().pdescs()) == {
            'a_noise_scale_brightness'}
        assert loaded.evaluate().values['a_noise_scale_brightness'] == 2


@pytest.mark.parametrize('likelihoods, path, message', [
    (dict(c=dict(type='gauss')), ['likelihoods'],
     r"names unknown observations \['c'\]"),
    (dict(b=dict(type='gauss', weights=dict(moment1=2))),
     ['likelihoods', 'b'], r"does not have: \['moment1'\]"),
    (dict(b=dict(type='gaus')), ['likelihoods', 'b'], "unknown type"),
    (dict(type='gauss', fitted_noise=dict(moment0=dict(jitter=True))),
     ['likelihoods'], r"observation 'a': the options of the likelihood"),
    ('gauss', ['likelihoods'], "must be a dictionary; it is 'gauss'")])
def test_the_likelihoods_have_the_paths_of_their_errors(
        tmp_path, likelihoods, path, message):
    datasets = [
        noisy_image(tmp_path / 'a.fits', 1),
        noisy_image(tmp_path / 'b.fits', 2)]
    with pytest.raises((ConfigError, ValueError), match=message) as error:
        gbkfit.load(dict(
            version=VERSION, root=str(tmp_path), galaxies=[GALAXY],
            observations=[imaged('a'), imaged('b')], datasets=datasets,
            params=PARAMS, likelihoods=likelihoods))
    assert getattr(error.value, 'config_path', path)[:len(path)] == path


def test_a_fit_fits_the_observations_with_data(tmp_path):
    # The others are evaluated alongside (e.g. a prediction of a band
    # without data), at the values of the fit
    observations = [observation(name='prediction'), imaged()]
    config = dict(
        version=VERSION, root=str(tmp_path), galaxies=[GALAXY],
        observations=observations,
        datasets=[None, noisy_image(tmp_path / 'image.fits')],
        params=PARAMS,
        fitter=dict(type='scipy.least_squares'),
        bootstrap=dict(nsamples=3, scheme=dict(image=dict(type='gauss'))))
    with gbkfit.load(config) as loaded, gbkfit.load(
            config | dict(
                observations=observations[1:],
                datasets=config['datasets'][1:])) as alone:
        assert loaded.objective().observations() == (1,)
        assert loaded.evaluate().objective.merits.chi2 == pytest.approx(
            alone.evaluate().objective.merits.chi2, rel=1e-6)
        best = loaded.fit().best()
        assert best.free == pytest.approx(alone.fit().best().free, rel=1e-4)
        outputs = loaded.outputs(
            loaded.evaluate(best.free), data=True)
        kinds = {}
        for output in outputs.values():
            kinds.setdefault(output.ids.get('observation'), set()).add(
                output.kind)
        assert kinds['prediction'] == {'model'}
        assert {'model', 'data', 'residual', 'wresidual'} \
            <= kinds['image']
        # A bootstrap refits the data alone, as the fit
        bootstrap = loaded.bootstrap(best.elements)
        assert len(bootstrap.samples) == 3 and not bootstrap.failures


def test_a_setup_without_data_states_the_likelihoods_of_its_fit():
    # E.g. a setup of mock data: checked against the observations, they
    # compare nothing until the observations have data
    loaded = gbkfit.load(dict(
        version=VERSION, galaxies=[GALAXY],
        observations=[observation(name='image')], params=PARAMS,
        likelihoods=dict(image=dict(type='gauss', weights=2))))
    assert loaded.objective() is None
    assert loaded.likelihoods().observations() == ()
    with pytest.raises(ValueError, match=r"does not have: \['spectra'\]"):
        gbkfit.load(dict(
            version=VERSION, galaxies=[GALAXY],
            observations=[observation(name='image')], params=PARAMS,
            likelihoods=dict(type='gauss', weights=dict(spectra=2))))


def test_an_observation_of_mocks_is_paired_with_data_in_one_line(
        tmp_path):
    # Its grid serves without data, e.g. to draw mocks; paired with
    # data, that of the data: one configuration of an observation draws
    # mocks and fits data of any grid
    fits.writeto(tmp_path / 'image.fits', np.zeros((8, 8)))
    data = dict(type='pixel_brightness', data='image.fits')
    config = dict(
        version=VERSION, root=str(tmp_path), galaxies=[GALAXY],
        params=PARAMS)
    with gbkfit.load(config | dict(
            observations=[observation()], datasets=[data])) as loaded:
        assert loaded.objective().observations() == (0,)
    with gbkfit.load(config | dict(
            observations=observation(size=[8, 6]),
            datasets=data)) as loaded:
        assert loaded.group().observations()[0].size() == (8, 8)
    with gbkfit.load(config | dict(observations=[observation(
            size=[8, 6])])) as loaded:
        assert loaded.group().observations()[0].size() == (8, 6)
        assert loaded.objective() is None


def test_a_setup_takes_likelihoods_of_its_group():
    from gbkfit.model import galaxy_parser
    from gbkfit.objective import Likelihoods
    from gbkfit.observation import ObservationGroup, observation_parser
    from gbkfit.params import ParamSpace

    def group():
        return ObservationGroup(
            galaxy_parser.load(GALAXY),
            observation_parser.load(observation()))
    params = ParamSpace.from_properties(
        group().pdescs(), PARAMS['properties'])
    with pytest.raises(ValueError, match="of another group"):
        gbkfit.Setup(group(), params, Likelihoods(group()))


def test_the_outputs_of_an_evaluation_are_its_own():
    # The plan reuses its arrays of the models: the outputs of a second
    # evaluation must not overwrite those of the first
    loaded = gbkfit.load(dict(
        version=VERSION, galaxies=[GALAXY], observations=[observation()],
        params=PARAMS))
    first = loaded.outputs(loaded.evaluate())
    model = next(o for o in first.values() if o.kind == 'model')
    before = np.array(model.value.data)
    loaded.outputs(loaded.evaluate(dict(rpt_s=3.0)))
    np.testing.assert_array_equal(model.value.data, before)


def test_the_extra_outputs_of_planes_behind_lenses_are_in_their_folders():
    # Two planes have outputs of the same names, e.g. their light
    from gbkfit.model import Extra
    from gbkfit.setup._outputs import _extra_output
    paths = {
        _extra_output(Extra(
            name, dict(observation='image') | ids, np.zeros(2), 'T', 'D')
        ).path
        for name, ids in (
            ('source_cube', dict(plane='plane1')),
            ('source_cube', dict(plane='plane2')),
            ('bdata', dict(plane='plane2', galaxy='arc', component='gas')),
            ('dcube_hi', {}))}
    assert paths == {
        'observations/image/planes/plane1/source_cube.fits',
        'observations/image/planes/plane2/source_cube.fits',
        'observations/image/planes/plane2/galaxies/arc/components/gas/'
        'bdata.fits',
        'observations/image/extra/dcube_hi.fits'}


def test_a_configuration_without_data_cannot_fit():
    loaded = gbkfit.load(dict(
        version=VERSION, galaxies=[GALAXY], observations=[observation()],
        params=PARAMS))
    assert loaded.objective() is None
    model = loaded.group_plan().model_h(loaded.evaluate().values)[0]
    assert model['brightness'].data.sum() > 0
    with pytest.raises(ValueError, match="a fit needs a fitter"):
        loaded.fit()


def test_a_configuration_of_a_fit_without_data_loads_but_does_not_fit():
    # With workers even of MPI outside a job, e.g. to draw mocks: audit
    # 2026-10-31 #27, #28
    pytest.importorskip('mpi4py')
    loaded = gbkfit.load(dict(
        version=VERSION, galaxies=[GALAXY], observations=[observation()],
        params=PARAMS, fitter=dict(type='scipy.least_squares'),
        workers=dict(type='mpi')))
    assert loaded.objective() is None and loaded.pool() is None
    loaded.evaluate()
    with pytest.raises(ValueError, match="a fit needs data"):
        loaded.fit()


def test_the_drivers_given_replace_those_of_the_configuration():
    from gbkfit.driver import DriverHost
    driver = DriverHost()
    loaded = gbkfit.load(
        dict(version=VERSION, galaxies=[GALAXY],
             observations=[observation()], params=PARAMS,
             driver=dict(type='cuda')),
        drivers={None: driver})
    assert loaded.group_plan().observation_drivers() == (driver,)


def test_configs_resolve_relative_paths_against_their_root(tmp_path):
    # Their directory, or their section 'root', relative to it, or the
    # folder of their project
    config = tmp_path / 'configs' / 'fit.yaml'
    config.parent.mkdir()
    config.write_text(f"version: {VERSION}\ngalaxies: {{}}\nroot: ../data\n")
    file = setup.read_config(str(config), ('galaxies',))
    assert file.config == dict(galaxies=[{}])
    assert file.root == str(tmp_path / 'data')
    config.write_text(f"version: {VERSION}\ngalaxies: {{}}\n")
    assert setup.read_config(str(config), ('galaxies',)).root == \
        str(config.parent)
    with pytest.raises(ConfigError, match="fitter: missing"):
        setup.read_config(str(config), ('galaxies', 'fitter'))
    gbkfit.project.create(str(tmp_path))
    assert setup.read_config(str(config), ('galaxies',)).root == \
        str(tmp_path)


def load_plan(galaxy=GALAXY, **sections):
    """
    The plan of the ObservationGroup of a galaxy (GALAXY by default) and
    the sections of a configuration, on its drivers.
    """
    cfg = dict(galaxies=[galaxy]) | sections
    group, _ = _config._load_observation_group(cfg)
    from gbkfit.driver import DriverHost
    return group.plan(*_config._load_placement(
        cfg, group, _config._load_drivers(cfg), DriverHost()))


def test_observations_use_the_drivers_of_the_configuration():
    # One driver: every observation has it
    plan = load_plan(
        driver=HOST,
        observations=[observation(name='a'), observation(name='b')])
    a, b = plan.observation_drivers()
    assert a is b
    # Several: each observation names its own
    plan = load_plan(
        drivers=dict(cpu1=HOST, cpu2=HOST),
        observations=[
            observation(name='a', driver='cpu2'),
            observation(name='b', driver='cpu1'),
            observation(name='c', driver='cpu2')])
    a, b, c = plan.observation_drivers()
    assert a is c and a is not b
    # None: the host
    plan = load_plan(observations=[observation()])
    assert plan.observation_drivers()[0].type() == 'host'


# A galaxy with mass, seen as a spectral cube
MASSIVE = dict(
    components=[dict(
        type='line_thin_disk', loose=False, tilted=False,
        rnodes=dict(max=4, sep=1), rptraits=dict(type='exponential'),
        vptraits=dict(type='mass'), dptraits=dict(type='uniform'))],
    mass=[dict(type='halo', name='halo', profile=dict(
        type='pseudo_isothermal', parameterisation='density_radius'))],
    distance=dict(type='parameter'))

CUBE = dict(
    type='pixel_spectra',
    size=[8, 8],
    spectral=dict(size=5, convention='relativistic'))


def test_galaxies_with_mass_use_the_drivers_of_the_configuration():
    # For their stage, as observations do for their models
    def drivers(galaxy, **sections):
        plan = load_plan(galaxy, **sections)
        return plan.galaxy_drivers()[0], plan.observation_drivers()[0]
    # One driver: the galaxy has it; several: it names its own
    galaxy, observation = drivers(MASSIVE, driver=HOST, observations=[CUBE])
    assert galaxy is observation
    several = dict(drivers=dict(cpu1=HOST, cpu2=HOST),
                   observations=[CUBE | dict(driver='cpu1')])
    galaxy, observation = drivers(MASSIVE | dict(driver='cpu1'), **several)
    assert galaxy is observation
    galaxy, observation = drivers(MASSIVE | dict(driver='cpu2'), **several)
    assert galaxy is not observation
    with pytest.raises(ConfigError, match="the galaxy must name its driver"):
        drivers(MASSIVE, **several)
    # None: the host
    galaxy, _ = drivers(MASSIVE, observations=[CUBE])
    assert galaxy.type() == 'host'


def test_galaxies_without_mass_follow_their_observations():
    # Without the option, a galaxy has the driver of the observations
    # that see it, if they have one, else the host (its stage is for
    # them)
    several = dict(drivers=dict(cpu1=HOST, cpu2=HOST))
    plan = load_plan(**several, observations=[observation(driver='cpu1')])
    assert plan.galaxy_drivers() == plan.observation_drivers()
    plan = load_plan(**several, observations=[
        observation(name='a', driver='cpu1'),
        observation(name='b', driver='cpu2')])
    galaxy, = plan.galaxy_drivers()
    assert galaxy.type() == 'host'
    assert galaxy not in plan.observation_drivers()


def test_a_setup_in_python_places_its_galaxies_as_its_configuration():
    # The rule of the galaxies without mass was the loader's alone: in
    # Python, one went on the host while its observation ran on another
    # driver, a copy at every evaluation; audit 2026-11-11 g#1
    from gbkfit.driver import DriverHost
    from gbkfit.params import ParamSpace
    cpu1, cpu2 = DriverHost(), DriverHost()
    mass = dict(mass=MASSIVE['mass'], distance=MASSIVE['distance'])
    config = dict(
        version=VERSION, drivers=dict(cpu1=HOST, cpu2=HOST),
        galaxies=[
            # With mass: its own driver; without: that of the
            # observations that see it, if they share one, else the
            # host
            GALAXY | mass | dict(name='m', driver='cpu2'),
            GALAXY | dict(name='a'),
            GALAXY | dict(name='b'),
            GALAXY | dict(name='c', driver='cpu2')],
        observations=[
            observation(name='o1', driver='cpu1'),
            observation(name='o2', driver='cpu2')],
        seen=[['m', 'a', 'b'], ['b', 'c']])
    group, _ = _config._load_observation_group(config)
    properties = dict.fromkeys(group.pdescs(), 1.0)
    names = {id(cpu1): 'cpu1', id(cpu2): 'cpu2'}

    def placed(setup):
        plan = setup.group_plan()
        return [
            [names.get(id(driver), driver.type()) for driver in drivers]
            for drivers in (plan.galaxy_drivers(), plan.observation_drivers())]
    with gbkfit.load(
            config | dict(params=dict(properties=properties)),
            drivers=dict(cpu1=cpu1, cpu2=cpu2)) as loaded:
        from_config = placed(loaded)
    with gbkfit.Setup(
            group, ParamSpace.from_properties(group.pdescs(), properties),
            placement=dict(o1=cpu1, o2=cpu2, m=cpu2, c=cpu2)) as built:
        in_python = placed(built)
    assert from_config == in_python == [
        ['cpu2', 'cpu1', 'host', 'cpu2'], ['cpu1', 'cpu2']]


@pytest.mark.parametrize('sections, message', [
    (dict(drivers=dict(cpu1=HOST, cpu2=HOST), observations=[observation()]),
     "must name its driver"),
    (dict(drivers=dict(cpu=HOST), observations=[observation(driver='gpu')]),
     "unknown driver 'gpu'"),
    (dict(driver=HOST, observations=[observation(driver='cpu')]),
     "unknown driver 'cpu'"),
    (dict(driver=HOST, drivers=dict(cpu=HOST), observations=[observation()]),
     "not both"),
    # The form of configurations before drivers were declared at the
    # top
    (dict(observations=[observation(driver=HOST)]),
     "declares at its top level"),
])
def test_driver_errors(sections, message):
    with pytest.raises(ConfigError, match=message):
        load_plan(**sections)


def test_workers_are_on_drivers_of_the_configuration(tmp_path):
    config = dict(
        version=VERSION, root=str(tmp_path), galaxies=[GALAXY],
        drivers=dict(cpu1=HOST, cpu2=HOST),
        observations=[imaged(driver='cpu1')],
        datasets=[image(tmp_path / 'image.fits')], params=PARAMS)
    workers = dict(type='threads', drivers=['cpu1', 'cpu2'])
    with gbkfit.load(config | dict(workers=workers)) as loaded:
        values = loaded.params().evaluate()
        assert loaded.pool().size() == 2
        assert loaded.pool().map(Objective.chi2, [values] * 3) == \
            pytest.approx([loaded.objective().chi2(values)] * 3, rel=1e-12)
    assert gbkfit.load(config).pool() is None
    workers = dict(type='threads', drivers=['gpu'])
    with pytest.raises(ConfigError, match="unknown driver 'gpu'"):
        gbkfit.load(config | dict(workers=workers))
    assert gbkfit.describe(config | dict(workers=workers)).problems


def test_depth_order_has_galaxies_and_groups_of_them():
    from gbkfit.observation import DepthGroup
    order = _config._load_depth_order(['fg', {'pair': ['a', 'b']}])
    assert order == ['fg', DepthGroup('pair', ('a', 'b'))]
    with pytest.raises(ConfigError, match="a group is"):
        _config._load_depth_order([{'pair': ['a', 'b'], 'other': ['c']}])


def test_a_configuration_is_described_without_devices(tmp_path):
    # Its problems with their paths, its parameters; a driver of cuda is
    # checked by type only (no CuPy), and the rules of what observations
    # see are checked without plans
    config = dict(
        version=VERSION, driver=dict(type='cuda'), galaxies=[GALAXY],
        observations=[observation()], params=PARAMS)
    description = gbkfit.describe(config)
    assert description.problems == ()
    assert set(description.params.pdescs()) >= {'xpos', 'rpt_s'}
    stars = dict(
        type='pixel_spectra', tracer=dict(type='losvd'),
        size=[8, 8], spectral=dict(
        size=11, convention='relativistic'))
    described = gbkfit.describe(config | dict(observations=[stars]))
    (problem,) = described.problems
    assert problem.severity == 'error' and problem.path == ['observations', 0]
    assert described.params is None


def test_the_front_door_lists_its_names():
    # ConfigError was only at gbkfit.utils.parseutils, and dir(gbkfit)
    # did not list load: audit 2026-10-31 #60
    assert gbkfit.ConfigError is ConfigError
    assert {'load', 'describe', 'ConfigError'} <= set(dir(gbkfit))


def test_describe_checks_the_rules_of_a_fit():
    # An optimizer without a start passed describe, and failed at load:
    # audit 2026-10-31 #26
    params = dict(properties=PARAMS['properties'] | dict(
        rpt_s=dict(min=1, max=4)))
    description = gbkfit.describe(dict(
        version=VERSION, galaxies=[GALAXY], observations=[observation()],
        params=params, fitter=dict(type='scipy.least_squares')))
    errors = [p for p in description.problems if p.severity == 'error']
    assert len(errors) == 1 and "needs option 'value'" in errors[0].message


@pytest.mark.parametrize('observed', [
    dict(type='pixel_moments', orders=[1],
         spectral=dict(step=10, convention='optical')),
    dict(type='pixel_spectra',
         spectral=dict(size=31, step=10, convention='optical'))])
def test_a_line_of_a_name_needs_the_rest_of_the_axis(observed):
    # It passed the checks, and its fit failed when it started
    disk = dict(
        type='line_thin_disk', loose=False, tilted=False, lines=['halpha'],
        rnodes=dict(max=4, sep=1), rptraits=dict(type='exponential'),
        vptraits=dict(type='uniform', direction='tan'),
        dptraits=dict(type='uniform'))

    def problems(**spectral):
        config = dict(
            version=VERSION, galaxies=[dict(components=[disk])],
            observations=[observation(**observed | dict(
                spectral=observed['spectral'] | spectral))],
            params=dict(properties=PARAMS['properties'] | dict(
                vsys=0, vpt_vt=100, dpt_a=10)))
        return [(p.path, p.message) for p in gbkfit.describe(config).problems
                if p.severity == 'error']
    [(path, message)] = problems()
    assert path == ['observations', 0, 'spectral', 'rest']
    assert "need the rest" in message
    assert problems(rest='6562.8 Angstrom') == []


@pytest.mark.parametrize('xpos, warns', [(0, False), (500, True)])
def test_a_model_off_its_data_is_said_to_be(tmp_path, caplog, xpos, warns):
    # A fit of a galaxy outside its image stopped with "the fit cannot
    # move", or ended at a wrong answer, and nothing said why
    params = dict(properties=PARAMS['properties'] | dict(xpos=xpos))
    config = dict(
        version=VERSION, root=str(tmp_path), galaxies=[GALAXY],
        observations=[imaged()],
        datasets=[noisy_image(tmp_path / 'image.fits')],
        params=params, fitter=dict(type='scipy.least_squares'))

    def warned():
        messages = [
            record.getMessage() for record in caplog.records
            if 'no light of the model' in record.getMessage()]
        caplog.clear()
        return messages
    with gbkfit.load(config) as loaded:
        loaded.outputs(loaded.evaluate())
        expected = [
            "no light of the model falls on 'image' · check xpos and "
            "ypos"] if warns else []
        assert warned() == expected
        with pytest.raises(RuntimeError, match='cannot move') if warns \
                else contextlib.nullcontext():
            loaded.fit()
        assert warned() == expected


@pytest.mark.parametrize('xpos, kinds', [(0, []), (500, ['no_light'])])
def test_a_fit_that_ended_with_no_light_on_its_data_says_so(
        tmp_path, xpos, kinds):
    # A grid ends anywhere: that of a galaxy outside its image, "Done"
    properties = PARAMS['properties'] | dict(
        xpos=xpos, rpt_s=dict(min=1, max=4, n=4))
    with gbkfit.load(dict(
            version=VERSION, root=str(tmp_path), galaxies=[GALAXY],
            observations=[imaged()],
            datasets=[noisy_image(tmp_path / 'image.fits')],
            params=dict(properties=properties),
            fitter=dict(type='grid', uncertainty=dict(covariance=False)))
    ) as loaded:
        result = loaded.fit()
    assert [warning.kind for warning in result.warnings] == kinds
    for warning in result.warnings:
        assert warning.message == (
            "no light of the model falls on 'image' · check xpos and ypos")


def two_galaxies(**sections):
    """
    The configuration of two galaxies of GALAXY (a and b) and two
    observations of them, with no parameters given, and sections.
    """
    return dict(
        version=VERSION,
        galaxies=[GALAXY | dict(name='a'), GALAXY | dict(name='b')],
        observations=[observation(), observation()],
        params=dict(properties={})) | sections


def test_the_section_seen_says_what_each_observation_sees():
    # One item for each observation, in their order: null for
    # everything, or names of galaxies, one or a list of them
    group, _ = _config._load_observation_group(
        two_galaxies(seen=[None, 'b']))
    assert group.seen_galaxies(0) == (0, 1)
    assert group.seen_galaxies(1) == (1,)
    group, _ = _config._load_observation_group(two_galaxies())
    assert group.seen_galaxies(1) == (0, 1)


@pytest.mark.parametrize('seen, path, message', [
    ('b', ['seen'], "a list of one item for each observation"),
    ([3, None], ['seen', 0], "null (everything), or a name or a list"),
    ([None], ['seen'], "seen has 1 items for 2 observations"),
    ([None, ['c']], ['seen', 1], "there are no galaxies or components")])
def test_the_section_seen_is_checked_at_its_path(seen, path, message):
    description = gbkfit.describe(two_galaxies(seen=seen))
    [error] = [
        p for p in description.problems
        if p.severity == 'error' and p.path[:1] == ['seen']]
    assert error.path == path
    assert message in error.message


@pytest.mark.parametrize('properties, path, message', [
    # Of the fitter: at the root in describe, and with no path at load,
    # which checked it in Setup; audit 2026-11-11 g#5
    (dict(rpt_a=dict(solve=dict(
        type='gauss', mean=1, std_aicp=[0.1, 10], likelihood='profiled'))),
     ['fitter'], "need a fit that minimises the aicp"),
    # Of the parameters
    (dict(rpt_s=dict(min=1, max=4)),
     ['params', 'properties', 'rpt_s', 'value'], "needs option 'value'"),
])
def test_the_rules_of_a_fit_are_at_the_options_they_are_about(
        properties, path, message):
    # The same in describe and at load: of options that are invalid
    # together, ValueErrors (see ConfigError)
    from gbkfit.config import error_location
    config = dict(
        version=VERSION, galaxies=[GALAXY], observations=[observation()],
        params=dict(properties=PARAMS['properties'] | properties),
        fitter=dict(type='scipy.least_squares'))
    (problem,) = gbkfit.describe(config).problems
    assert problem.path == path and message in problem.message
    with pytest.raises(ValueError, match=message) as error:
        gbkfit.load(config)
    assert error_location(error.value)[0] == path


def test_a_setup_that_fails_closes_what_it_made(tmp_path, monkeypatch):
    # Its plan and its objective, which hold the memory of devices:
    # close never runs for a setup that was not made
    from gbkfit.observation import GroupPlan
    from gbkfit.parallel import WorkersThreads
    closed = []
    for cls in (GroupPlan, Objective):
        def close(self, close=cls.close):
            closed.append(type(self))
            close(self)
        monkeypatch.setattr(cls, 'close', close)

    def fail(*args):
        raise RuntimeError("no device")
    config = dict(
        version=VERSION, root=str(tmp_path), galaxies=[GALAXY],
        observations=[imaged()],
        datasets=[image(tmp_path / 'image.fits')], params=PARAMS)
    monkeypatch.setattr(WorkersThreads, 'start', fail)
    with pytest.raises(RuntimeError, match="no device"):
        gbkfit.load(config | dict(workers=dict(
            type='threads', drivers=[HOST])))
    assert set(closed) == {Objective, GroupPlan}
    closed.clear()
    monkeypatch.setattr(gbkfit.setup._setup, 'Objective', fail)
    with pytest.raises(RuntimeError, match="no device"):
        gbkfit.load(config)
    assert set(closed) == {GroupPlan}


def test_describe_checks_the_names_of_the_drivers():
    # Load refused a name that describe let through
    (problem,) = gbkfit.describe(dict(
        version=VERSION, galaxies=[GALAXY],
        observations=[observation(driver='gpu 0')], params=PARAMS,
        drivers={'gpu 0': HOST})).problems
    assert problem.path == ['drivers', 'gpu 0']
    assert "invalid name 'gpu 0'" in problem.message


def test_configurations_in_python_take_quantities_and_numpy_values():
    # A round trip through JSON refused them, though the options take
    # them
    import astropy.units as u
    size = np.array([8, 8])
    config = dict(
        version=VERSION, galaxies=[GALAXY], params=PARAMS,
        lines=dict(line=6563 * u.AA), observations=[observation(
            size=size, oversampling=[np.int64(2), np.int64(2)])])
    plain = _config._config_file(config).config
    assert plain['lines']['line'] == 6563 * u.AA
    assert plain['observations'][0]['size'] == [8, 8]
    with gbkfit.load(config) as loaded:
        model = loaded.group_plan().model_h(loaded.evaluate().values)[0]
        assert model['brightness'].data.shape == (8, 8)


def test_the_units_of_a_configuration_are_read_as_fits_reads_them(tmp_path):
    # Several '/', which the FITS standard allows; names are not
    # corrected
    import astropy.units as u
    data = image(tmp_path / 'image.fits')
    config = dict(
        version=VERSION, root=str(tmp_path), galaxies=[GALAXY],
        observations=[imaged()], datasets=[data], params=PARAMS)
    data['unit'] = 'erg/s/cm2/Angstrom'
    with gbkfit.load(config) as loaded:
        dataset = loaded.likelihoods().datasets()[0]
        assert next(iter(dataset.values())).unit() == (
            u.erg / u.s / u.cm ** 2 / u.Angstrom)
    data['unit'] = 'ERG/S'
    with pytest.raises(
            ValueError, match=r"^datasets\[0\].unit: unit 'ERG/S' invalid"):
        gbkfit.load(config)


def test_the_datasets_of_a_setup_are_those_of_its_observations(tmp_path):
    # One for each observation, in their order, null for one without
    # data; of the kind of its observation: errors at the dataset
    config = dict(
        version=VERSION, root=str(tmp_path), galaxies=[GALAXY],
        observations=[observation(name='a'), imaged('b')], params=PARAMS)
    data = image(tmp_path / 'image.fits')
    with gbkfit.load(config | dict(datasets=[None, data])) as loaded:
        assert loaded.likelihoods().observations() == (1,)
    with pytest.raises(ConfigError, match=(
            r"the section has 1 datasets for 2 observations: give one for "
            r"each observation, in their order \(null for one without "
            r"data\)")) as error:
        gbkfit.load(config | dict(datasets=[data]))
    assert error.value.config_path == ['datasets']
    maps = dict(type='pixel_moments', moment0=dict(data=data['data']))
    with pytest.raises(ValueError, match="data of pixel moments") as error:
        gbkfit.load(config | dict(datasets=[maps, None]))
    assert error.value.config_path == ['datasets', 0]
    # Described: an observation without its grid has no data
    described = gbkfit.describe(config | dict(datasets=[None, None]))
    assert [(p.path, p.message) for p in described.problems] == [
        (['observations', 1, 'size'],
         "needed without data; give it, or pair the observation with data")]


# Code review 2026-12 (setup pass)

def describe_problems(**sections):
    """The problems of the description of a configuration of GALAXY."""
    config = dict(
        version=VERSION, galaxies=[GALAXY], observations=[observation()],
        params=PARAMS) | sections
    return [(p.severity, p.path, p.message)
            for p in gbkfit.describe(config).problems]


def test_a_description_says_why_it_cannot_be_fitted():
    # A fit without data was only a warning: a tool could not tell
    # that it would fail before running it
    def refusal(**sections):
        config = dict(
            version=VERSION, galaxies=[GALAXY], observations=[observation()],
            params=PARAMS) | sections
        return gbkfit.describe(config).fit_refusal()
    fitter = dict(type='scipy.least_squares')
    assert "needs a fitter" in refusal()
    assert "needs data" in refusal(fitter=fitter)
    assert refusal(fitter=fitter, mock={}) is None
    fixed = dict(properties=PARAMS['properties'] | dict(rpt_s=2))
    assert "none is" in refusal(fitter=fitter, mock={}, params=fixed)
    # An error comes first
    assert refusal(fitter=fitter, galaxies=3) is None


def test_a_driver_error_does_not_hide_the_rest():
    # One driver typo left the galaxies and parameters undescribed
    config = dict(
        version=VERSION, galaxies=[GALAXY], observations=[observation()],
        params=PARAMS, driver=dict(type='hostt'))
    description = gbkfit.describe(config)
    assert description.group is not None and description.params is not None
    [(severity, path, _)] = describe_problems(driver=dict(type='hostt'))
    assert (severity, path) == ('error', ['driver'])


@pytest.mark.parametrize('sections, path', [
    (dict(fitter='scipy.least_squares'), ['fitter']),
    (dict(lines=['halpha']), ['lines']),
    (dict(galaxies=3), ['galaxies']),
    (dict(root=3), ['root'])])
def test_sections_of_the_wrong_type_have_their_paths(sections, path):
    # They were at the root of the configuration
    [(_, at, message)] = describe_problems(**sections)
    assert at == path and 'section' not in message


@pytest.mark.parametrize('sections, path', [
    (dict(drivers=dict(cpu=HOST),
          workers=dict(type='threads', drivers=['cpu', 'gpu'])),
     ['workers', 'drivers', 1]),
    (dict(workers=dict(type='threads', drivers=[HOST, dict(type='hostt')])),
     ['workers', 'drivers', 1]),
    (dict(depth_order=['a', dict(b=['c'], d=['e'])]), ['depth_order', 1])])
def test_items_have_their_index_in_their_paths(sections, path):
    # Of the workers' drivers, inline ones were not checked by describe
    [(severity, at, _)] = describe_problems(**sections)
    assert (severity, at) == ('error', path)


def test_null_sections_load_as_absent_or_empty(tmp_path):
    # datasets: null (an observation without data, as the schema has
    # it) was [{}], a dataset without a type; galaxies: null was a
    # galaxy without components
    assert describe_problems(
        datasets=None, mock=None, likelihoods=None, seen=None,
        depth_order=None, lenses=None) == []
    [(_, path, message)] = describe_problems(galaxies=None)
    assert (path, message) == (['galaxies'], "missing")


def test_a_configuration_of_mock_data_can_be_fitted():
    # It was warned that a fit needs data
    fitter = dict(type='scipy.least_squares')
    assert describe_problems(fitter=fitter, mock={}) == []
    [(severity, path, _)] = describe_problems(fitter=fitter)
    assert (severity, path) == ('warning', ['fitter'])


def test_a_parameter_of_the_likelihoods_cannot_be_declared_again():
    # The message said it was a parameter of the galaxies
    likelihoods = dict(
        type='gauss',
        fitted_noise=dict(brightness=dict(scale=True, scale_min=0.5)))
    [(_, path, message)] = describe_problems(
        observations=[observation(name='obs')], mock={},
        likelihoods=likelihoods,
        pdescs=dict(obs_noise_scale_brightness=dict(type='scalar')))
    assert path == ['pdescs'] and 'likelihoods' in message


@pytest.mark.parametrize('text, message', [
    ('[1, 2]', "dictionary of sections; it is a list"),
    ('3', "dictionary of sections; it is 3"),
    (f'version: "{VERSION}"', "must be an integer")])
def test_configuration_files_of_the_wrong_form(tmp_path, text, message):
    # A list was "the configuration has no version"
    filename = tmp_path / 'config.yaml'
    filename.write_text(text)
    with pytest.raises(ConfigError, match=message):
        setup.read_config(str(filename))


def test_names_repeated_in_json_are_refused(tmp_path):
    # The last one won, silently (YAML refuses them)
    filename = tmp_path / 'config.json'
    filename.write_text(
        f'{{"version": {VERSION}, "params": {{}}, "params": {{}}}}')
    with pytest.raises(ConfigError, match="'params'"):
        setup.read_config(str(filename))


def test_a_configuration_in_python_has_no_sources():
    # It had {} for a Sources
    config = dict(
        version=VERSION, galaxies=[GALAXY], observations=[observation()],
        params=PARAMS)
    assert gbkfit.describe(config).sources is None


def test_an_unknown_line_is_an_error_of_the_configuration():
    # It was a ValueError, logged as a bug with its traceback
    galaxy = dict(components=[dict(
        type='line_thin_disk', loose=False, tilted=False,
        rnodes=dict(max=4, sep=1), rptraits=dict(type='exponential'),
        vptraits=dict(type='arctan', direction='tan'),
        dptraits=dict(type='uniform'), lines=['halpha', 'nope'])])
    with pytest.raises(ConfigError, match="no line 'nope'") as error:
        gbkfit.model.galaxy_parser.load(galaxy)
    assert error.value.config_path == ['components', 0, 'lines', 1]


# Code review 2026-12 (setup proposals)


def test_a_galaxy_alone_may_name_a_driver_and_lines_of_its_setups():
    # A setup places it on a driver, and may declare its lines: neither
    # is a problem of the galaxy alone
    galaxy = dict(driver='gpu', components=[dict(
        type='line_thin_disk', loose=False, tilted=False,
        rnodes=dict(max=4, sep=1), rptraits=dict(type='exponential'),
        vptraits=dict(type='arctan', direction='tan'),
        dptraits=dict(type='uniform'), lines=['mgii2796'])])
    lines = gbkfit.model.LineCatalogue({'mgii2796': '2796.35 Angstrom'})
    described = setup.describe_galaxy(galaxy, lines=lines)
    assert described.problems == () and described.galaxy is not None
    # Without the lines, the line is unknown, and only the line
    problems = setup.describe_galaxy(galaxy).problems
    assert [list(p.path) for p in problems] == [['components', 0, 'lines', 0]]


def test_a_lens_alone_is_described_with_its_problems_at_their_paths():
    # A name of a piece that is not one, at the piece; without problems,
    # the lens, of the parameters of its pieces
    lens = dict(name='lens', redshift=0.5, source_redshift=1.5, pieces=[
        dict(type='sie', name='main lens'), dict(type='shear')])
    described = setup.describe_lens(lens)
    assert described.lens is None
    assert [list(p.path) for p in described.problems] == [['pieces', 0]]
    lens['pieces'][0]['name'] = 'main'
    described = setup.describe_lens(lens)
    assert described.problems == ()
    assert 'main_theta_e' in described.lens.pdescs()


def test_the_files_of_a_lens_alone_are_relative_to_its_root(tmp_path):
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CTYPE2='DEC--TAN', CRVAL1=150, CRVAL2=2,
        CRPIX1=4.5, CRPIX2=4.5, CDELT1=-1 / 3600, CDELT2=1 / 3600,
        BUNIT='arcsec'))
    root = tmp_path / 'project'
    root.mkdir()
    for name in ('x.fits', 'y.fits'):
        fits.writeto(root / name, np.zeros((8, 8)), header)
    lens = dict(name='lens', redshift=0.5, pieces=[dict(
        type='deflection_map', alpha_x='x.fits', alpha_y='y.fits')])
    assert setup.describe_lens(lens).lens is None
    described = setup.describe_lens(lens, str(root))
    assert described.problems == () and described.lens is not None


def test_a_dumped_setup_loads_as_the_same(tmp_path):
    # Every section, of several drivers: the same parameters and
    # evaluation, and the same configuration when dumped again; its data
    # are beside it
    (tmp_path / 'data').mkdir()
    datasets = [
        noisy_image(tmp_path / 'data' / 'a.fits', 1),
        noisy_image(tmp_path / 'data' / 'b.fits', 2)]
    names = ['xpos', 'ypos', 'posa', 'incl', 'rpt_a', 'rpt_s']
    properties = {
        f'{galaxy}_{name}': PARAMS['properties'][name]
        for galaxy in ('g', 'h') for name in names}
    config = dict(
        version=VERSION, root=str(tmp_path / 'data'),
        drivers=dict(cpu1=HOST, cpu2=HOST),
        galaxies=[GALAXY | dict(name='g'), GALAXY | dict(name='h')],
        observations=[
            imaged('a', driver='cpu1', oversampling=[2, 2], instrument=dict(
                psf=dict(type='gauss', sigma=1))),
            imaged('b', driver='cpu2')],
        seen=[None, 'h'], depth_order=[dict(pair=['g', 'h'])],
        cosmology=dict(type='published', name='Planck15'),
        datasets=datasets,
        likelihoods=dict(b=dict(type='gauss', fitted_noise=dict(
            brightness=dict(scale=True, scale_min=0.1)))),
        pdescs=dict(ratio=dict(type='scalar', min=0)),
        params=dict(
            properties=properties | dict(
                h_separation=1, b_noise_scale_brightness=2, ratio=0.5,
                h_rpt_a='ratio * g_rpt_a'),
            derived=dict(total='g_rpt_a + h_rpt_a')),
        fitter=dict(type='scipy.least_squares'),
        workers=dict(type='threads', drivers=[HOST]),
        bootstrap=dict(nsamples=3, scheme=dict(type='gauss')))
    filename = str(tmp_path / 'fits' / 'dumped.yaml')

    def check_same(actual, expected):
        assert actual.evaluate().values == expected.evaluate().values
        assert tuple(actual.evaluate().objective.merits) == pytest.approx(
            tuple(expected.evaluate().objective.merits), rel=1e-12)
    with gbkfit.load(config) as expected:
        expected.dump(filename)
        dumped = setup.read_config(filename).config
        # Again, over its own files
        with gbkfit.load(filename) as loaded:
            check_same(loaded, expected)
            loaded.dump(filename, overwrite=True)
            check_same(loaded, expected)
        with gbkfit.load(filename) as loaded:
            check_same(loaded, expected)
    assert setup.read_config(filename).config == dumped
    assert [item['data'] for item in dumped['datasets']] == [
        'dumped_a_brightness_d.fits', 'dumped_b_brightness_d.fits']
    assert dumped['seen'] == [None, ['h']]
    assert dumped['depth_order'] == [dict(pair=['g', 'h'])]
    assert list(dumped['pdescs']) == ['ratio']
    assert dumped['workers'] == config['workers']


def test_a_dumped_setup_has_the_paths_of_files_elsewhere(tmp_path):
    # Of a user likelihood: relative to the configuration, wherever the
    # setup was made (here, also in JSON)
    (tmp_path / 'user.py').write_text(
        'def difference(item, data, model, error, mask, params):\n'
        '    return 2 * (model - data)\n')
    config = dict(
        version=VERSION, root=str(tmp_path), galaxies=[GALAXY],
        observations=[imaged()],
        datasets=[noisy_image(tmp_path / 'image.fits')], params=PARAMS,
        likelihoods=dict(
            type='user', file='user.py', func='difference',
            form='residuals'))
    filename = str(tmp_path / 'fits' / 'dumped.json')
    with gbkfit.load(config) as expected:
        expected.dump(filename)
        dumped = setup.read_config(filename).config
        assert dumped['likelihoods']['file'] == '../user.py'
        with gbkfit.load(filename) as loaded:
            assert loaded.evaluate().objective.merits.chi2 \
                == pytest.approx(
                    expected.evaluate().objective.merits.chi2, rel=1e-12)


def test_a_setup_that_cannot_be_dumped_writes_nothing(tmp_path):
    # Over a file that exists, or of a Python function, which has no
    # configuration
    from gbkfit.objective import Likelihoods, LikelihoodUser
    with gbkfit.load(dict(
            version=VERSION, root=str(tmp_path), galaxies=[GALAXY],
            observations=[imaged()],
            datasets=[noisy_image(tmp_path / 'image.fits')],
            params=PARAMS)) as loaded:
        existing = tmp_path / 'existing.yaml'
        existing.write_text('mine')
        with pytest.raises(FileExistsError, match="existing.yaml"):
            loaded.dump(str(existing))
        likelihoods = Likelihoods(
            loaded.group(), loaded.likelihoods().datasets(),
            LikelihoodUser(lambda data, model, params: {}, 'residuals'))
        with gbkfit.Setup(
                loaded.group(), loaded.params(), likelihoods) as built:
            with pytest.raises(TypeError, match="Python function"):
                built.dump(str(tmp_path / 'fits' / 'dumped.yaml'))
    assert existing.read_text() == 'mine'
    assert {path.name for path in tmp_path.iterdir()} == {
        'image.fits', 'existing.yaml'}
