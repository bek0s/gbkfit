"""
Tests for setups: what gbkfit.load makes of a configuration, its
evaluations, fits and dumps.
"""

import astropy.units as u
import numpy as np
import pytest
from astropy.io import fits

import gbkfit
import gbkfit.project
from gbkfit import setup
from gbkfit.config import ConfigError
from gbkfit.dataset import Data, DatasetPixelBrightness, dataset_parser
from gbkfit.driver import DriverHost
from gbkfit.instrument import PSFGauss
from gbkfit.model import Extra, galaxy_parser
from gbkfit.objective import LikelihoodUser, Likelihoods, Objective
from gbkfit.observation import (
    DepthGroup, GroupPlan, ObservationGroup, observation_parser)
from gbkfit.parallel import WorkersThreads
from gbkfit.params import ParamScalarDesc, ParamSpace
from gbkfit.setup import _config
from gbkfit.setup._outputs import _extra_output
from support.setups import (
    GALAXY, HOST, PARAMS, VERSION, describe_problems, image, imaged, load_plan,
    noisy_image, observation, two_galaxies)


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


def test_a_setup_in_python_is_that_of_its_configuration(tmp_path):
    # Of the objects of the sections of the configuration: the group of
    # its galaxies and observations, and its parameters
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
    # With workers even of MPI outside a job, e.g. to draw mocks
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
        type='line_thin_disk',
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
    # driver, a copy at every evaluation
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
    order = _config._load_depth_order(['fg', {'pair': ['a', 'b']}])
    assert order == ['fg', DepthGroup('pair', ('a', 'b'))]
    with pytest.raises(ConfigError, match="a group is"):
        _config._load_depth_order([{'pair': ['a', 'b'], 'other': ['c']}])


def test_the_front_door_lists_its_names():
    # ConfigError was only at gbkfit.utils.parseutils, and dir(gbkfit)
    # did not list load
    assert gbkfit.ConfigError is ConfigError
    assert {'load', 'describe', 'ConfigError'} <= set(dir(gbkfit))


def test_the_section_seen_says_what_each_observation_sees():
    # One item for each observation, in their order: null for
    # everything, or names of galaxies, one or a list of them
    group, _ = _config._load_observation_group(
        two_galaxies(seen=[None, 'b']))
    assert group.seen_galaxies(0) == (0, 1)
    assert group.seen_galaxies(1) == (1,)
    group, _ = _config._load_observation_group(two_galaxies())
    assert group.seen_galaxies(1) == (0, 1)


def test_a_setup_that_fails_closes_what_it_made(tmp_path, monkeypatch):
    # Its plan and its objective, which hold the memory of devices:
    # close never runs for a setup that was not made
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


def test_configurations_in_python_take_quantities_and_numpy_values():
    # A round trip through JSON refused them, though the options take
    # them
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


def test_a_configuration_of_mock_data_can_be_fitted():
    # It was warned that a fit needs data
    fitter = dict(type='scipy.least_squares')
    assert describe_problems(fitter=fitter, mock={}) == []
    [(severity, path, _)] = describe_problems(fitter=fitter)
    assert (severity, path) == ('warning', ['fitter'])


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
