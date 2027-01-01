"""
Tests for the problems of configurations: what is wrong or missing is
said at its option (gbkfit.describe).
"""

import contextlib

import numpy as np
import pytest
from astropy.io import fits

import gbkfit
from gbkfit import setup
from gbkfit.config import ConfigError, ConfigProblem, error_location
from gbkfit.math.curves import Sersic
from gbkfit.model.mass.spherical import curve_sphere
from support.setups import (
    GALAXY, HOST, PARAMS, VERSION, describe_problems, image, imaged, load_plan,
    noisy_image, observation, two_galaxies)
from support.spheroids import DISTANCE, JEANS_PROPERTIES, JEANS_SPHEROID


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


def bulge_and_disk(rmax, *thick):
    """
    A galaxy of a sphere of n = 1 and re = 2, which has 25% of its light
    beyond 4 arcsec, and of a thick disk, if wanted, whose observations
    have a depth axis; and the values of its parameters.
    """
    bulge = dict(
        type='continuum_spheroid', name='bulge', rmax=rmax,
        profile=dict(type='sersic'))
    disk = GALAXY['components'][0] | dict(
        type='continuum_thick_disk', name='disk',
        rhtraits=dict(type='gauss', zmax=4))
    properties = dict(
        bulge_xpos=0, bulge_ypos=0, bulge_ie=1, bulge_re=2, bulge_n=1)
    if thick:
        properties |= {
            f'disk_{name}': value
            for name, value in (
                PARAMS['properties'] | dict(rht_s=1)).items()}
    return dict(components=[bulge, *([disk] if thick else [])]), properties


def test_an_rmax_that_cuts_the_light_is_warned_of_at_its_option():
    # Where it cuts: on a depth axis, not in the projection of an image.
    # Once, of two observations
    def problems(*options):
        galaxy, properties = bulge_and_disk(*options)
        return gbkfit.describe(dict(
            version=VERSION, galaxies=[galaxy],
            observations=[observation(name='a'), observation(name='b')],
            params=dict(properties=properties))).problems
    assert not problems(4)
    assert not problems(12, 'thick')
    assert problems(4, 'thick') == (ConfigProblem(
        'warning', ['galaxies', 0, 'components', 0, 'rmax'],
        'the largest radius cuts 25% of the light · raise it to 9.1 '
        'arcsec'),)
    # The least of two digits that cuts no more than 1%
    sphere = curve_sphere(Sersic(1))
    assert 1 - sphere.mass(9.1 / 2) < 0.01 < 1 - sphere.mass(9.0 / 2)


@pytest.mark.parametrize('rmax, kinds', [(4, ['light_cut']), (12, [])])
def test_a_fit_that_ended_with_its_light_cut_says_so(tmp_path, rmax, kinds):
    # The start is warned of when the setup is loaded
    galaxy, properties = bulge_and_disk(rmax, 'thick')
    properties |= dict(
        bulge_ie=dict(min=1, max=4, n=4), disk_rpt_s=2)
    with gbkfit.load(dict(
            version=VERSION, root=str(tmp_path), galaxies=[galaxy],
            observations=[imaged()],
            datasets=[noisy_image(tmp_path / 'image.fits')],
            params=dict(properties=properties),
            fitter=dict(type='grid', uncertainty=dict(covariance=False)))
    ) as loaded:
        result = loaded.fit()
    assert [warning.kind for warning in result.warnings] == kinds
    for warning in result.warnings:
        assert warning.message.startswith(
            'galaxies[0].components[0].rmax: the largest radius cuts 25%')


def test_stars_without_a_solution_are_warned_of(tmp_path, caplog):
    # Round stars over a thin disk: at the start, in an evaluation, and
    # at the best solution of a fit
    disk = dict(
        type='disk', name='disk', surface=dict(type='exponential'),
        vertical=dict(type='thin'))
    galaxy = dict(
        components=[
            JEANS_SPHEROID | dict(unsolved_light=0.9, solved_radius=10)],
        mass=[dict(type='point', name='bh'), disk], distance=DISTANCE)
    properties = JEANS_PROPERTIES | dict(
        mass_disk_log_m=10, mass_disk_rd=1,
        stars_i0=[dict(value=2, min=1, max=4)])
    message = (
        'galaxies[0].components[0].unsolved_light: the Jeans equations '
        'have no solution for some of its stars, the nearest ')
    with gbkfit.load(dict(
            version=VERSION, root=str(tmp_path), galaxies=[galaxy],
            observations=[imaged()],
            datasets=[noisy_image(tmp_path / 'image.fits')],
            params=dict(properties=properties),
            fitter=dict(type='scipy.least_squares'))) as loaded:
        result = loaded.fit()
        (warning,) = [w for w in result.warnings if w.kind == 'unsolved']
        assert warning.message.startswith(message)
        assert caplog.messages.count(warning.message) == 1
        loaded.outputs(loaded.evaluate())
        assert caplog.messages.count(warning.message) == 2


def test_the_solves_are_checked_before_any_plan(tmp_path):
    # Describe gives the problems of the solved elements at their
    # parameter, as the objective would raise them; without data there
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
    assert problem.path == ['params', 'properties', 'rpt_a']
    assert problem.message == (
        "rpt_a cannot be solved: the model is not linear in it; fit it "
        "instead")
    del config['datasets']
    config['observations'] = [observation()]
    assert not gbkfit.describe(config).problems
    config['mock'] = dict(seed=1)
    (mocked,) = gbkfit.describe(config).problems
    assert mocked.message == problem.message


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


def test_describe_checks_the_rules_of_a_fit():
    # An optimizer without a start passed describe, and failed at load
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
        type='line_thin_disk', lines=['halpha'],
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
    # which checked it in Setup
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
    config = dict(
        version=VERSION, galaxies=[GALAXY], observations=[observation()],
        params=dict(properties=PARAMS['properties'] | properties),
        fitter=dict(type='scipy.least_squares'))
    (problem,) = gbkfit.describe(config).problems
    assert problem.path == path and message in problem.message
    with pytest.raises(ValueError, match=message) as error:
        gbkfit.load(config)
    assert error_location(error.value)[0] == path


def test_describe_checks_the_names_of_the_drivers():
    # Load refused a name that describe let through
    (problem,) = gbkfit.describe(dict(
        version=VERSION, galaxies=[GALAXY],
        observations=[observation(driver='gpu 0')], params=PARAMS,
        drivers={'gpu 0': HOST})).problems
    assert problem.path == ['drivers', 'gpu 0']
    assert "invalid name 'gpu 0'" in problem.message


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
        type='line_thin_disk',
        rnodes=dict(max=4, sep=1), rptraits=dict(type='exponential'),
        vptraits=dict(type='arctan', direction='tan'),
        dptraits=dict(type='uniform'), lines=['halpha', 'nope'])])
    with pytest.raises(ConfigError, match="no line 'nope'") as error:
        gbkfit.model.galaxy_parser.load(galaxy)
    assert error.value.config_path == ['components', 0, 'lines', 1]


def test_a_galaxy_alone_may_name_a_driver_and_lines_of_its_setups():
    # A setup places it on a driver, and may declare its lines: neither
    # is a problem of the galaxy alone
    galaxy = dict(driver='gpu', components=[dict(
        type='line_thin_disk',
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
