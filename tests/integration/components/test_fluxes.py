"""
Tests of the fluxes and the magnitudes of the components of a galaxy
(see GalaxyFunctions): they are those of their images.
"""

import copy

import astropy.units as u
import numpy as np
import pytest

from gbkfit.dataset import Data, DatasetPixelBrightness
from gbkfit.driver import DriverHost
from gbkfit.fitting import fitter_parser
from gbkfit.grid import make_grid
from gbkfit.model import (
    ContinuumParticles, ContinuumTracer, DepthAxis, Galaxy, LineCatalogue,
    galaxy_parser, lines_from)
from gbkfit.objective import Likelihoods, Objective
from gbkfit.observation import ObservationGroup, ObservationPixelBrightness
from gbkfit.params import EvaluationError, param_space_parser


# An image of 48 arcsec: all the light of the components
SIZE, STEP = 192, 0.25
CENTRE = dict(xpos=0.3, ypos=-0.2)
VIEW = CENTRE | dict(posa=30, incl=60)
RNODES = [0, 1, 2, 3, 4]
EXPONENTIAL = dict(type='exponential')
DISK = dict(
    type='continuum_thin_disk', rnodes=RNODES, rptraits=EXPONENTIAL)
DISK_VALUES = VIEW | dict(rpt_a=2, rpt_s=1.5)
THICK = DISK | dict(
    type='continuum_thick_disk', rhtraits=dict(type='gauss', zmax=2))
BLOBS = dict(a=[1, -0.1], r=[2, 5], t=[20, 200], s=[0.8, 1], q=[0.5, 1],
             p=[10, 0])
BROKEN = dict(s1=2, s2=0.8, rb=2.5, w=0.3)
CORE = dict(re=1.5, n=1.5, rb=0.8, g=0.2, b=4)
FERRERS = dict(rout=4, b=1.5)
BULGE = dict(
    type='continuum_spheroid', profile=dict(type='sersic'),
    shape=dict(type='flattened'), rmax=20)
BULGE_VALUES = VIEW | dict(ie=2, re=1.5, n=1.5, q=0.4)


def disk(*rptraits, **options):
    """A thin disk of the given density polar traits."""
    return DISK | dict(rptraits=list(rptraits)) | options


def prefixed(prefix, values):
    """The values of the parameters of a component, or of a trait."""
    return {f'{prefix}_{name}': value for name, value in values.items()}


def light_of(galaxy, values, nz=None):
    """The sum of the light of a galaxy times the area of a pixel."""
    depth = None if nz is None else DepthAxis(
        nz, STEP, -(nz / 2 - 0.5) * STEP)
    light = galaxy.plan_light(dtype=np.float64).evaluate(
        values, make_grid((SIZE, SIZE), STEP), depth)
    return light.sum() * STEP ** 2


@pytest.mark.parametrize('component, values, nz', [
    (DISK, DISK_VALUES, None),
    (disk(dict(type='gauss_ring')),
     VIEW | dict(rpt_a=2, rpt_r=3, rpt_s=0.6), None),
    (disk(dict(type='broken_exponential')),
     VIEW | prefixed('rpt', dict(a=2) | BROKEN), None),
    (disk(dict(type='core_sersic')),
     VIEW | prefixed('rpt', dict(a=2) | CORE), None),
    (disk(dict(type='ferrers')),
     VIEW | prefixed('rpt', dict(a=2) | FERRERS), None),
    # Flat, with its tail
    (disk(dict(type='uniform')), VIEW | dict(rpt_a=2), None),
    # A density that changes sign, whose clouds have more light
    (disk(dict(type='nw_uniform')),
     VIEW | dict(rpt_a=[3, 1, -1, 0.5, 0.3]), None),
    # Waves, which add nothing to the disk that they perturb
    (disk(EXPONENTIAL, dict(type='nw_harmonic', order=2),
          dict(type='nw_harmonic', order=0)),
     DISK_VALUES | dict(
         rpt2_a=[0, 1, 1, 0.5, 0.2], rpt2_p=[0, 10, 20, 30, 40],
         rpt3_a=[0, 0.5, -0.2, 0.1, 0.05]), None),
    (disk(dict(type='nw_distortion')),
     VIEW | dict(rpt_a=[1, 1, 0.5, -0.3, -0.1], rpt_p=[0, 10, 20, 30, 40],
                 rpt_s=[1, 1, 2, 2, 1.5]), None),
    *((disk(dict(type=f'mixture_{kind}', nblobs=2)),
       VIEW | prefixed('rpt', BLOBS | more), None)
      for kind, more in dict(
          exponential={}, gauss={}, ggauss=dict(b=[1.5, 3]),
          moffat=dict(b=[4, 5])).items()),
    (disk(dict(type='map', size=[3, 2], step=1.5)),
     VIEW | dict(rpt_a=[1, 2, 0, -0.5, 3, 1]), None),
    (THICK, DISK_VALUES | dict(incl=80, rht_s=0.4), 128),
    (THICK | dict(clouds=dict(type='fixed_flux', cflux=0.01, seed=1)),
     DISK_VALUES | dict(rht_s=0.4), 128),
    (BULGE, BULGE_VALUES, None),
    (BULGE | dict(profile=dict(type='broken_exponential')),
     VIEW | dict(i0=2, q=0.4) | BROKEN, None),
    (BULGE | dict(profile=dict(type='core_sersic')),
     VIEW | dict(ib=2, q=0.4) | CORE, None),
    (BULGE | dict(profile=dict(type='ferrers')),
     VIEW | dict(i0=2, q=0.4) | FERRERS, None),
    (BULGE | dict(profile=dict(type='nodewise'), rnodes=[0, 2, 5, 20]),
     VIEW | dict(i=[3, 1, 0.1], q=0.7), None),
    (dict(type='continuum_thick_bar', profile=dict(type='ferrers'), rmax=20),
     VIEW | dict(azim=40, i0=2, p=0.5, q=0.4) | FERRERS, None),
    (dict(type='continuum_thick_bar', profile=dict(type='sersic'), rmax=20,
          shape=dict(type='boxy')),
     VIEW | dict(azim=40, ie=2, re=1.5, n=1, p=0.5, q=0.4, c0=1.5), None),
    (dict(type='continuum_thin_bar', profile=dict(type='ferrers'), rmax=20,
          shape=dict(type='boxy')),
     VIEW | dict(azim=40, i0=2, p=0.5, c0=1.5) | FERRERS, None),
    (dict(type='continuum_spheroid', profile=dict(type='mge', ngauss=2),
          rmax=20),
     VIEW | dict(i0=[2, 0.5], sigma=[1, 3], q=[0.9, 0.3]), None),
    (dict(type='continuum_point', name='star'),
     prefixed('star', CENTRE | dict(flux=3)), None)])
def test_a_flux_is_the_light_of_the_image(component, values, nz):
    # Seen from any side, with the light beyond the last node
    galaxy = galaxy_parser.load(dict(components=[copy.deepcopy(component)]))
    bound = galaxy.plan_functions().bind(values)
    assert bound['flux']() == pytest.approx(
        light_of(galaxy, values, nz), rel=3e-3)


def test_the_flux_of_particles_is_their_sum():
    rng = np.random.default_rng(1)
    table = dict(zip(
        ('x', 'y', 'z', 'vx', 'vy', 'vz', 'flux'), rng.random((7, 20))))
    galaxy = Galaxy([ContinuumParticles(table)])
    values = VIEW | dict(vsys=0)
    flux = galaxy.plan_functions().bind(values)['flux']()
    assert flux == pytest.approx(table['flux'].sum(), rel=1e-12)
    assert flux == pytest.approx(light_of(galaxy, values), rel=1e-6)


def stars(unit=None, bands=None, **options):
    """A galaxy of a bulge, a disk and a nucleus of one light."""
    light = {k: v for k, v in dict(unit=unit, bands=bands).items() if v}
    return dict(components=[
        BULGE | dict(name='bulge') | light, DISK | dict(name='disk') | light,
        dict(type='continuum_point', name='nucleus') | light]) | options


STARS = prefixed('bulge', BULGE_VALUES) | prefixed('disk', DISK_VALUES) \
    | prefixed('nucleus', CENTRE | dict(flux=1.5))


def test_the_bulge_to_total_ratio_as_a_derived_value():
    group = ObservationGroup(
        [galaxy_parser.load(stars())],
        [ObservationPixelBrightness((8, 8), 1)])
    params = param_space_parser.load(
        dict(properties=STARS, derived=dict(bt='flux_bulge() / flux()')),
        pdescs=group.pdescs(), constants=group.constants(),
        function_names=group.function_names())
    derived = params.derived_values(
        params.evaluate(), group.plan().functions())
    parts = [
        light_of(galaxy_parser.load(dict(components=[component])), values)
        for component, values in ((BULGE, BULGE_VALUES), (DISK, DISK_VALUES))]
    assert derived['bt'] == pytest.approx(
        parts[0] / (sum(parts) + 1.5), rel=1e-3)


@pytest.mark.parametrize('unit, band', [
    ('MJy/sr', None), ('nJy/arcsec2', None),
    # Units that a band turns into one per frequency
    ('1e-18 erg/s/cm2/Angstrom/arcsec2', 'r'), ('mK', 'r')])
def test_magnitudes_are_those_of_the_image(unit, band):
    # Of an image in nJy per pixel, which sees the galaxy dimmed by its
    # redshift
    with lines_from(LineCatalogue(bands=dict(r='6166 Angstrom'))):
        galaxy = galaxy_parser.load(stars(
            unit, None if band is None else [band], redshift=0.4))
        observation = ObservationPixelBrightness(
            (SIZE, SIZE), STEP, unit='nJy/pix',
            tracer=ContinuumTracer(band))
    functions = galaxy.plan_functions()
    image = ObservationGroup([galaxy], [observation]).plan(
        DriverHost()).model_h(STARS)[0]['brightness'].data
    bound = functions.bind(STARS)
    magnitude = (image.sum(dtype=float) * u.nJy).to_value(u.ABmag)
    assert bound['abmag']() == pytest.approx(magnitude, abs=2e-3)
    # Those of its components add up to it
    parts = [
        10 ** (-0.4 * bound[f'abmag_{name}']())
        for name in ('bulge', 'disk', 'nucleus')]
    assert -2.5 * np.log10(sum(parts)) == pytest.approx(bound['abmag']())


def fit_of_a_bulge(ie, **options):
    """
    The best fit of a mock image of a bulge, its brightness ie set by
    the given property, with its magnitude as a derived value.
    """
    galaxy = galaxy_parser.load(dict(
        components=[BULGE | dict(unit='Jy/sr')], redshift=0))

    def group_of(image):
        dataset = DatasetPixelBrightness(
            Data(image, error=np.full((24, 24), 0.01), unit='Jy/sr'), step=0.5)
        return ObservationGroup(
            [galaxy], [ObservationPixelBrightness.from_data(dataset)]), dataset
    group, _ = group_of(np.zeros((24, 24)))
    truth = group.plan().model_h(BULGE_VALUES)[0]['brightness'].data
    noise = np.random.default_rng(1).normal(0, 0.01, truth.shape)
    group, dataset = group_of(truth + noise)
    space = param_space_parser.load(
        dict(properties=BULGE_VALUES | dict(
            ie=ie, re=dict(value=1.3, min=0.5, max=5)),
            derived=dict(mag='abmag()', q2='q ** 2')) | options,
        pdescs=group.pdescs(), function_names=group.function_names())
    objective = Objective(
        group.plan(), Likelihoods(group, [dataset]), space.solves())
    result = fitter_parser.load(dict(type='scipy.least_squares')).fit(
        objective, space)
    return result.best(), galaxy.plan_functions().bind(BULGE_VALUES)


def test_the_magnitude_of_a_solved_brightness():
    # Its value is that of the solved brightness, which the errors do
    # not know: it has none, and no prior can read it
    solve = dict(solve=dict(type='gauss', mean=0, std=100))
    best, bound = fit_of_a_bulge(solve)
    assert best.derived['mag'] == pytest.approx(bound['abmag'](), abs=1e-2)
    errors = best.covariance.derived_std
    assert np.isnan(errors['mag'])
    assert errors['q2'] == 0
    free, _ = fit_of_a_bulge(dict(value=1, min=0, max=10))
    assert 0 < free.covariance.derived_std['mag'] < 0.1
    with pytest.raises(EvaluationError, match="make them free"):
        fit_of_a_bulge(solve, priors=[
            dict(type='gauss', expr='mag', mean=20, std=1)])


def names(components, **options):
    """The functions of the light of a galaxy of the components."""
    galaxy = galaxy_parser.load(
        dict(components=copy.deepcopy(components)) | options)
    return [name for name in galaxy.plan_functions().names()
            if name.startswith(('flux', 'abmag'))]


def test_lights_that_do_not_add_up_have_no_total():
    bulge, disk_ = BULGE | dict(name='bulge'), DISK | dict(name='disk')
    each = ['flux_bulge', 'flux_disk']
    assert names([bulge, disk_]) == ['flux', *each]
    # Of another unit, or of lines
    assert names([bulge, disk_ | dict(unit='MJy/sr')]) \
        == [*each, 'abmag_disk']
    assert names([bulge, disk_ | dict(type='line_thin_disk')]) == each


def test_components_without_a_flux():
    # A cone, whose walls cut each other, and a disk that is cut; the
    # flux of the others is then not that of the galaxy. Dust has none
    bulge = BULGE | dict(name='bulge')
    cut = DISK | dict(name='disk', sptraits=dict(type='rrange'))
    cone = THICK | dict(name='cone', type='continuum_cone')
    dust = THICK | dict(name='dust', type='dust_thick_disk')
    for component in (cut, cone):
        assert names([bulge, component]) == ['flux_bulge']
    assert names([bulge, dust]) == ['flux', 'flux_bulge']
    # A point without a name has its parameter flux
    assert names([dict(type='continuum_point')]) == []
