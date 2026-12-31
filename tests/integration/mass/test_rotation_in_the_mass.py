"""
Tests for disks that rotate in the mass of their galaxy: the velocity
trait 'mass', and mass that follows the components of light.
"""

import copy
import functools
import logging

import numpy as np
import pytest
import scipy.integrate
import scipy.special

from gbkfit.driver import DriverHost
from gbkfit.grid import SpectralAxis
from gbkfit.model import Capability, Extras, LineThinDisk, galaxy_parser
from gbkfit.model._galaxy_stage import GalaxyStage
from gbkfit.model.components import traits
from gbkfit.model.components._nodal import subring_radii, tail_radii
from gbkfit.model.components.component_traits import KinematicTraits
from gbkfit.model.components.disks._profiles import NodalDiskDensity
from gbkfit.model.distance import DistanceParameter
from gbkfit.model.mass import (
    MassModel, VerticalSech2, _exponential, mass_component_parser)
from gbkfit.observation import ObservationGroup, ObservationPixelSpectra
from gbkfit.params import ModelEvaluationError, ParamSpace
from support.mass import (
    CONTEXT, DISK, DISK_PROPERTIES, DISTANCE, KPC_PER_ARCSEC, MASS,
    MASS_PROPERTIES, disk_galaxy, evaluate, mass_model, with_traits)


@pytest.mark.parametrize('thickness, disk_type', [
    ('thin', 'smooth'),
    ('thick', 'smooth'),
    ('thick', 'clouds')])
def test_mass_trait_is_the_circular_velocity_at_the_subnodes(
        driver, thickness, disk_type):
    # A disk with the trait 'mass' is the disk whose node-wise
    # tangential velocity at its subnodes is the circular velocity of
    # the mass of its galaxy, at the radii of the subnodes in kpc (a
    # disk of no light that matters beyond its last ring, where the one
    # given at the subnodes keeps its last value, and the one of the
    # mass goes on)
    thick = thickness == 'thick'
    massive = disk_galaxy(
        disk_type, dict(type='mass'), MASS, DISTANCE, thick=thick)
    given = disk_galaxy(
        disk_type,
        dict(type='nw_uniform', direction='tan', sampling='subrings'),
        thick=thick)
    subrnodes = np.array(given.constants()['subrnodes'])
    vcirc = np.sqrt(mass_model(MASS).vcirc2(
        subrnodes * 10 * 0.0048481368, MASS_PROPERTIES, CONTEXT))
    assert vcirc.max() > 100
    properties = DISK_PROPERTIES | dict(rpt_s=1.2)
    if thick:
        properties |= dict(rht_s=1)
    np.testing.assert_allclose(
        evaluate(
            driver, massive, properties | MASS_PROPERTIES),
        evaluate(
            driver, given, properties | dict(vpt_vt=vcirc)),
        rtol=1e-6, atol=1e-7)


def test_mass_trait_parameters_and_round_trip():
    galaxy = disk_galaxy(
        'smooth', dict(type='mass'), MASS, DISTANCE, thick=True)
    # The trait has no parameters: those of the distance and the mass
    # are the galaxy's
    assert not any(name.startswith('vpt') for name in galaxy.pdescs())
    assert set(MASS_PROPERTIES) <= set(galaxy.pdescs())
    dumped = galaxy_parser.dump(galaxy)
    assert dumped['mass'] == MASS
    assert dumped['distance'] == DISTANCE
    assert galaxy_parser.dump(galaxy_parser.load(copy.deepcopy(dumped))) \
        == dumped


def test_a_distance_is_needed_where_arcsec_meet_kpc():
    # By the components that move in the mass, the mass that follows a
    # component, and the tables of radii in angles or measured at a
    # distance; not by mass alone, of radii in kpc, nor by components
    # that the mass does not move
    message = "it has no distance"
    with pytest.raises(ValueError, match="'traced' follows the densities"):
        galaxy_parser.load(dict(
            components=[DISK | dict(
                type='line_thin_disk', name='hi',
                vptraits=dict(type='arctan', direction='tan'))],
            mass=[dict(type='traced_disk', name='traced', component='hi')]))
    for radii, distance in (dict(value=[1, 2], unit='arcsec'), None), (
            dict(value=[1, 2], unit='kpc'), 10):
        table = dict(type='table', name='t', radii=radii,
                     velocities=[10, 20])
        if distance is not None:
            table['assumed_distance'] = distance
        with pytest.raises(ValueError, match=message):
            galaxy_parser.load(dict(mass=[table]))
    alone = galaxy_parser.load(dict(mass=copy.deepcopy(MASS)))
    assert 'distance' not in alone.pdescs()
    values = {k: v for k, v in MASS_PROPERTIES.items() if k != 'distance'}
    radius = np.array([0.5, 1.0])
    # Of a halo of no overdensity: any epoch
    np.testing.assert_allclose(
        alone.plan_functions().bind(values)['vcirc'](radius),
        np.sqrt(mass_model(MASS).vcirc2(radius, values, CONTEXT)),
        rtol=1e-12)
    assert 'kpc_per_arcsec' not in alone.plan_functions().names()
    disk_galaxy('smooth', dict(type='arctan', direction='tan'), MASS)


def test_a_distance_is_above_0():
    # At 0, an arcsec would be no length at all
    valid = DistanceParameter().pdescs()['distance'].valid_range()
    assert not valid.contains(0) and valid.contains(1e-6)


def test_mass_trait_mass_and_distance():
    # Mass that no component uses is for profiles or derived values:
    # see ObservationGroup, which warns of it unused
    # Of an unnamed component, "the component" (its error path says
    # which)
    with pytest.raises(ValueError, match=(
            "the 'mass' velocity traits of the component need the mass of "
            "their galaxy")):
        disk_galaxy('smooth', dict(type='mass'))
    own = disk_galaxy(
        'smooth', dict(type='arctan', direction='tan'), MASS, DISTANCE)
    assert not own.components_use_mass() and own.moved_by_mass() == ()
    assert disk_galaxy(
        'smooth', dict(type='mass'), MASS, DISTANCE).moved_by_mass() == (0,)
    with pytest.raises(ValueError, match="moves in the mass of its galaxy"):
        disk_galaxy('smooth', dict(type='mass'), MASS)
    # A distance without mass gives the length of an arcsec to the
    # derived values, e.g. of an arctan disk at z ~ 1.5, and the galaxy
    # says that it gives it
    galaxy = disk_galaxy(
        'smooth', dict(type='arctan', direction='tan'), distance=DISTANCE)
    functions = galaxy.plan_functions((0.0, 0.0)).bind(dict(distance=10))
    assert functions['kpc_per_arcsec'] == pytest.approx(0.048481, rel=1e-4)
    assert galaxy.gives()[Capability.DISTANCE] is None
    assert galaxy.gives()[Capability.MASS] == "it has no mass"


def test_tables_of_thick_disks_are_their_integrals():
    # Inside the range of the table of a vertical law (hz / rd from 1e-3
    # to 1), against the integral computed directly (beyond it)
    rng = np.random.default_rng(1)
    x = np.exp(rng.uniform(np.log(1e-3), np.log(1e3), 50))
    for eta in (2e-3, 0.08, 0.9):
        np.testing.assert_allclose(
            _exponential.vcirc2_shape(x, VerticalSech2.transform, eta),
            _exponential.vcirc2_shape_direct(
                x, functools.partial(VerticalSech2.transform, h=eta)),
            rtol=1e-6)


def test_disk_densities_are_azimuthal_means(driver):
    # The surface density of each density polar trait at the subnodes:
    # an exponential; a harmonic (mean 0); a circular blob, whose mean
    # is a exp(-(R - r)^2 / (2 s^2)) i0e(R r / s^2), narrow enough to
    # need more azimuths; none outside the ring that the disk selects.
    # The circular velocity that the disk takes from its galaxy is not
    # needed
    component = LineThinDisk.load(dict(
        rnodes=list(range(0, 21, 2)), rstep=0.5,
        rptraits=[
            dict(type='exponential'), dict(type='nw_harmonic', order=2),
            dict(type='mixture_gauss', nblobs=1)],
        vptraits=dict(type='mass'), dptraits=dict(type='uniform'),
        sptraits=dict(type='rrange')))
    params = dict(
        xpos=0, ypos=0, posa=30, incl=60, vsys=0, rpt_a=1, rpt_s=4,
        rpt2_a=np.full(11, 0.5), rpt2_p=np.zeros(11), rpt3_r=15, rpt3_t=40,
        rpt3_a=0.5, rpt3_s=0.3, rpt3_q=1, rpt3_p=0, dpt_a=10, spt_rmin=0,
        spt_rmax=18)
    plan = component.density_disk().plan(driver, 0, np.dtype(np.float32))
    density = NodalDiskDensity(
        component.density_disk(), plan, params, KPC_PER_ARCSEC)
    radius = np.array(component.density_disk().subrnodes())
    selected = radius < 18
    blob = 0.5 * np.exp(-(radius - 15) ** 2 / (2 * 0.3 ** 2)) \
        * scipy.special.i0e(radius * 15 / 0.3 ** 2)
    np.testing.assert_allclose(
        density.surface_densities(radius * KPC_PER_ARCSEC),
        [np.exp(-radius / 4) * selected, 0 * radius, blob * selected],
        rtol=1e-5, atol=2e-6)


def map_density(cells, nx, ny, step, interp, x, y):
    """
    The density of a map of the given cells (row by row; see
    traits.RPTraitMap) at the points (x, y) of the plane of its disk.
    """
    padded = np.pad(np.reshape(cells, (ny, nx)), 1)
    if interp == 'nearest':
        i = np.floor(x / step + nx / 2).astype(int)
        j = np.floor(y / step + ny / 2).astype(int)
        inside = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
        return np.where(inside, padded[
            np.clip(j, -1, ny) + 1, np.clip(i, -1, nx) + 1], 0)
    # From the centre of the first cell, in the cells of the padding
    u = np.clip(x / step + nx / 2 - 0.5, -1, nx)
    v = np.clip(y / step + ny / 2 - 0.5, -1, ny)
    i = np.minimum(np.floor(u).astype(int), nx - 1)
    j = np.minimum(np.floor(v).astype(int), ny - 1)
    wu, wv = u - i, v - j
    return ((1 - wv) * ((1 - wu) * padded[j + 1, i + 1]
                        + wu * padded[j + 1, i + 2])
            + wv * ((1 - wu) * padded[j + 2, i + 1]
                    + wu * padded[j + 2, i + 2]))


@pytest.mark.parametrize('interp', ['linear', 'nearest'])
def test_disk_densities_are_exact_at_jumps(driver, interp):
    # A map (whose density jumps at the edges of its cells if nearest,
    # and has kinks through their centres if linear), and a selection
    # of 93 degrees of azimuth (which the trapezoid rule took as 66 /
    # 256 of a turn): the means of the exponential and of the map where
    # it is selected, against 2^21 azimuths per circle
    component = LineThinDisk.load(dict(
        rnodes=list(range(0, 21, 2)), rstep=0.5,
        rptraits=[
            dict(type='exponential'),
            dict(type='map', size=[6, 4], step=2.0, interp=interp)],
        vptraits=dict(type='uniform', direction='tan'),
        dptraits=dict(type='uniform'),
        sptraits=dict(type='azrange')))
    cells = np.random.default_rng(3).normal(size=24)
    params = dict(
        xpos=0, ypos=0, posa=30, incl=60, vsys=0, rpt_a=1, rpt_s=4,
        rpt2_a=cells, vpt_vt=100, dpt_a=10, spt_p=17, spt_s=93)
    plan = component.density_disk().plan(driver, 0, np.dtype(np.float32))
    density = NodalDiskDensity(
        component.density_disk(), plan, params, KPC_PER_ARCSEC)
    radius = np.array(component.density_disk().subrnodes())
    theta = (np.arange(2 ** 21) + 0.5) * 360 / 2 ** 21
    selected = np.abs((theta - 17 + 180) % 360 - 180) < 93 / 2
    expected = []
    for r in radius:
        values = map_density(
            cells, 6, 4, 2.0, interp, r * np.cos(np.deg2rad(theta)),
            r * np.sin(np.deg2rad(theta)))
        expected.append([
            np.exp(-r / 4) * np.mean(selected),
            np.mean(values * selected)])
    np.testing.assert_allclose(
        density.surface_densities(radius * KPC_PER_ARCSEC),
        np.transpose(expected), rtol=1e-5, atol=1e-6)


def test_disk_densities_see_small_blobs(driver):
    # Structure far narrower than the spacing of 4096 azimuths, which
    # the trapezoid rule could miss: a round Gaussian blob of
    # 0.01 arcsec at r = 15, whose mean is a exp(-(R - r)^2 / (2 s^2))
    # i0e(R r / s^2); a round cuspy blob (a generalised Gaussian of
    # shape 0.5) at r = 10, by quadrature split at its cusp; and a
    # distortion of width 0.01 along the rings, whose mean is a s erf(pi
    # R / (s sqrt(2))) / (R sqrt(2 pi))
    component = LineThinDisk.load(dict(
        rnodes=list(range(0, 21, 2)), rstep=0.5,
        rptraits=[
            dict(type='mixture_gauss', nblobs=1),
            dict(type='mixture_ggauss', nblobs=1),
            dict(type='nw_distortion')],
        vptraits=dict(type='uniform', direction='tan'),
        dptraits=dict(type='uniform')))
    params = dict(
        xpos=0, ypos=0, posa=30, incl=60, vsys=0, vpt_vt=100, dpt_a=10,
        rpt_r=15, rpt_t=40, rpt_a=1, rpt_s=0.01, rpt_q=1, rpt_p=0,
        rpt2_r=10, rpt2_t=-70, rpt2_a=1, rpt2_s=0.005, rpt2_b=0.5, rpt2_q=1,
        rpt2_p=0, rpt3_a=np.ones(11), rpt3_p=np.full(11, 40.0),
        rpt3_s=np.full(11, 0.01))
    plan = component.density_disk().plan(driver, 0, np.dtype(np.float64))
    density = NodalDiskDensity(
        component.density_disk(), plan, params, KPC_PER_ARCSEC)
    radius = np.array([10, 10.002, 15, 15.005, 15.02])

    def cusp(R):
        def blob(dtheta):
            rho = np.sqrt(max(R ** 2 + 100 - 20 * R * np.cos(dtheta), 0))
            return np.exp(-np.sqrt(rho / 0.005))
        return scipy.integrate.quad(
            blob, -np.pi, np.pi, points=[0], epsabs=1e-16, epsrel=1e-8,
            limit=400)[0] / (2 * np.pi)
    expected = [
        np.exp(-(radius - 15) ** 2 / (2 * 0.01 ** 2))
        * scipy.special.i0e(radius * 15 / 0.01 ** 2),
        [cusp(R) for R in radius],
        0.01 * scipy.special.erf(np.pi * radius / (0.01 * np.sqrt(2)))
        / (radius * np.sqrt(2 * np.pi))]
    np.testing.assert_allclose(
        density.surface_densities(radius * KPC_PER_ARCSEC), expected,
        rtol=1e-5, atol=1e-12)


@pytest.mark.parametrize('thickness', ['thin', 'thick'])
def test_disk_of_a_component_is_the_nodewise_disk_of_its_density(
        driver, thickness):
    # A disk whose mass follows a node-wise density (linear between the
    # subnodes, and 0 at the last) is the nodewise disk of that surface
    # density at the subnodes, and of the scale height of the density
    # (in kpc) if thick
    rnodes = list(range(0, 21, 2))
    brightness = np.append(np.linspace(1, 0.2, 10), 0)
    upsilon = 2e8
    subrnodes = np.array(subring_radii(rnodes, DISK['rstep']))
    thick = thickness == 'thick'
    disk = with_traits(
        DISK, rptraits=dict(type='nw_uniform'), vptraits=dict(type='mass'))
    disk |= dict(name='hi')
    properties = {
        f'hi_{name}': value for name, value in DISK_PROPERTIES.items()
        if name != 'rpt_s'} | dict(hi_rpt_a=brightness)
    if thick:
        disk = with_traits(disk, rhtraits=dict(type='sech2', zmax=8))
        properties |= dict(hi_rht_s=1)
    halo = dict(type='halo', name='halo', profile=dict(
        type='pseudo_isothermal', parameterisation='density_radius'))
    halo_properties = dict(distance=10, mass_halo_log_rho=8, mass_halo_rs=1)

    def galaxy(gas):
        return galaxy_parser.load(dict(
            components=[copy.deepcopy(disk)], mass=[gas, halo],
            distance=copy.deepcopy(DISTANCE)))

    following = galaxy(dict(type='traced_disk', name='gas', component='hi'))
    nodewise = galaxy(dict(
        type='disk', name='gas',
        surface=dict(
            type='nodewise', nodes=(subrnodes * KPC_PER_ARCSEC).tolist()),
        vertical=dict(type='sech2' if thick else 'thin')))
    sigma = upsilon * np.interp(subrnodes[:-1], rnodes, brightness)
    nodewise_properties = dict(mass_gas_log_sigma=np.log10(sigma))
    if thick:
        nodewise_properties |= dict(mass_gas_hz=KPC_PER_ARCSEC)
    np.testing.assert_allclose(
        evaluate(
            driver, following,
            properties | halo_properties | dict(mass_gas_upsilon=upsilon)),
        evaluate(
            driver, nodewise,
            properties | halo_properties | nodewise_properties),
        rtol=1e-5, atol=1e-7)


def test_a_disk_rotates_in_its_own_thin_mass_disk():
    # A thin mass disk that follows the density of its disk: the density
    # goes on as its tail beyond the last ring, to 0 at the end of the
    # tail, with no jump where a thin disk would pull infinitely: the
    # rotation is finite at every radius of its table
    disk = with_traits(DISK, vptraits=dict(type='mass')) | dict(name='gas')
    galaxy = galaxy_parser.load(dict(
        components=[disk],
        mass=[dict(type='traced_disk', name='hi', component='gas',
                   vertical=dict(type='thin')),
              dict(type='halo', name='halo', profile=dict(
                  type='pseudo_isothermal',
                  parameterisation='density_radius'))],
        distance=copy.deepcopy(DISTANCE)))
    params = {f'gas_{key}': value
              for key, value in DISK_PROPERTIES.items()} | dict(
        distance=10, mass_hi_upsilon=1e8, mass_halo_log_rho=7,
        mass_halo_rs=3)
    state = galaxy.plan_stage().evaluate(params).states[0]
    assert np.all(np.isfinite(state.rotation['vpt_vt']))


def test_disks_follow_components_of_their_galaxy():
    mass = [
        dict(type='traced_disk', name='gas', component='hi', rstep=1.0)]
    loaded = mass_component_parser.load(copy.deepcopy(mass))
    assert mass_component_parser.dump(loaded) == mass
    with pytest.raises(ValueError, match="has no component 'hi'"):
        disk_galaxy('smooth', dict(type='mass'), mass, DISTANCE)


def test_disk_follows_a_component_without_light():
    # The mass of a disk can follow a component whose light no
    # observation sees, here dust: thin, its gravity is that of the
    # nodewise disk of the surface density of the dust (as in
    # test_disk_of_a_component_is_ the_nodewise_disk_of_its_density), at
    # the subnodes of the disk it moves
    rnodes = list(range(0, 21, 2))
    opacity = np.append(np.linspace(1, 0.2, 10), 0)
    upsilon = 2e8
    stars = with_traits(DISK, vptraits=dict(type='mass')) \
        | dict(name='stars')
    dust = dict(
        type='dust_thick_disk', name='dust',
        rnodes=rnodes, rstep=DISK['rstep'],
        rptraits=dict(type='nw_uniform'),
        rhtraits=dict(type='sech2', zmax=8))
    galaxy = galaxy_parser.load(dict(
        components=[stars, dust],
        mass=[dict(type='traced_disk', name='gas', component='dust',
                   vertical=dict(type='thin'))],
        distance=copy.deepcopy(DISTANCE)))
    params = {
        f'{name}_{key}': value for name in ('stars', 'dust')
        for key, value in DISK_PROPERTIES.items()
        if f'{name}_{key}' in galaxy.pdescs()}
    params |= dict(
        dust_rpt_a=opacity, dust_rht_s=1, distance=10,
        mass_gas_upsilon=upsilon)
    subrnodes = np.array(subring_radii(rnodes, DISK['rstep']))
    nodewise = mass_model([dict(
        type='disk', name='gas',
        surface=dict(
            type='nodewise', nodes=(subrnodes * KPC_PER_ARCSEC).tolist()),
        vertical=dict(type='thin'))])
    sigma = upsilon * np.interp(subrnodes[:-1], rnodes, opacity)
    # At the subnodes; then at the radii of the tail
    rotation = galaxy.plan_stage().evaluate(params).states[0].rotation
    np.testing.assert_allclose(
        rotation['vpt_vt'][:len(subrnodes)],
        np.sqrt(nodewise.vcirc2(
            subrnodes * KPC_PER_ARCSEC,
            dict(mass_gas_log_sigma=np.log10(sigma)), CONTEXT)),
        rtol=1e-6)


def test_one_mass_trait_per_disk():
    KinematicTraits(
        [traits.VPTraitMass(), traits.VPTraitNWUniform('rad')],
        traits.DPTraitUniform())
    with pytest.raises(ValueError, match="at most one velocity trait"):
        KinematicTraits(
            [traits.VPTraitMass(), traits.VPTraitMass()],
            traits.DPTraitUniform())


def test_observations_of_a_galaxy_share_its_gravity(driver, monkeypatch):
    # The gravity of a galaxy is evaluated once, on its driver, for all
    # the observations of it, whatever their drivers and dtypes: here
    # one on the host and one on the driver of the galaxy
    calls = []
    evaluate_stage = GalaxyStage.evaluate

    def counted(self, params, *args):
        calls.append(params)
        return evaluate_stage(self, params, *args)
    monkeypatch.setattr(GalaxyStage, 'evaluate', counted)
    # Pressure support samples the profiles of the disk on that driver
    galaxy = disk_galaxy(
        'smooth', dict(type='mass'), MASS, DISTANCE,
        pressure_support=dict(type='jeans'))
    group = ObservationGroup([galaxy], [
        ObservationPixelSpectra(
            size=(32, 32), step=(1, 1),
            spectral=SpectralAxis(
                size=51, step=10, convention='relativistic'), dtype=dtype,
            name=name)
        for name, dtype in (('single', 'float32'), ('double', 'float64'))])
    params = ParamSpace.from_properties(
        group.pdescs(), DISK_PROPERTIES | MASS_PROPERTIES).evaluate()
    plan = group.plan(driver, dict(single=DriverHost()))
    assert plan.galaxy_drivers() == (driver,)
    single, double = plan.model_h(params)
    assert len(calls) == 1
    assert np.isfinite(single['spectra'].data).all()
    np.testing.assert_allclose(
        single['spectra'].data, double['spectra'].data, rtol=1e-5,
        atol=1e-7)


@pytest.mark.parametrize('stars_xpos', ['gas_xpos', 0.5])
def test_the_components_of_the_mass_have_one_centre(stars_xpos):
    # Two disks that rotate in the mass: at one centre (a tie), they are
    # evaluated; at two, the evaluation fails, at once (every evaluation
    # checks it, not only those with extras)
    disks = [
        with_traits(DISK, vptraits=dict(type='mass')) | dict(name=name)
        for name in ('gas', 'stars')]
    galaxy = galaxy_parser.load(dict(
        components=disks, mass=copy.deepcopy(MASS),
        distance=copy.deepcopy(DISTANCE)))
    properties = {
        f'{name}_{key}': value for name in ('gas', 'stars')
        for key, value in DISK_PROPERTIES.items()} | MASS_PROPERTIES
    properties |= dict(stars_xpos=stars_xpos)
    params = ParamSpace.from_properties(
        galaxy.pdescs(), properties).evaluate()
    stage = galaxy.plan_stage()
    if stars_xpos == 'gas_xpos':
        stage.evaluate(params)
        return
    with pytest.raises(ModelEvaluationError, match="different centres"):
        stage.evaluate(params)


@pytest.mark.parametrize('tilt, warns', [(10, False), (30, True)])
def test_the_gravity_warns_of_a_disk_far_from_flat(caplog, tilt, warns):
    # The gravity takes a warped disk flat: a tilt of 10 degrees across
    # its rings changes its circular velocity by about 0.2%, one of 30
    # by about 1.5%, and a warning says so (with extras)
    disk = with_traits(DISK, vptraits=dict(type='mass')) | dict(
        tilted=True)
    galaxy = galaxy_parser.load(dict(
        components=[disk], mass=copy.deepcopy(MASS),
        distance=copy.deepcopy(DISTANCE)))
    nodes = len(DISK['rnodes'])
    params = DISK_PROPERTIES | MASS_PROPERTIES | dict(
        posa=np.full(nodes, 30.0), incl=np.linspace(60, 60 + tilt, nodes))
    caplog.set_level(logging.WARNING)
    galaxy.plan_stage().evaluate(params, Extras())
    assert ('tilted by' in caplog.text) == warns


def test_the_gravity_writes_the_rotation_it_gives():
    # With extras, a table of the radii of the rotation it gives a disk,
    # the circular velocity of each mass component and of all (signed;
    # in Newtonian gravity, vnewton and vcirc are the same), the
    # pressure support, and the rotation: sqrt(vcirc^2 + pressure)
    galaxy = disk_galaxy(
        'smooth', dict(type='mass'), MASS, DISTANCE,
        pressure_support=dict(type='jeans'))
    params = DISK_PROPERTIES | MASS_PROPERTIES
    extra = Extras()
    states = galaxy.plan_stage().evaluate(params, extra).states
    table = extra.get('vpt_vt_rotation', component='component0')
    assert table.colnames == [
        'radius', 'radius_kpc', 'vcirc_stars', 'vcirc_gas', 'vcirc_halo',
        'vnewton', 'vcirc', 'pressure', 'vrot']
    # At the subnodes, and beyond, at the radii of the tail
    subrnodes = galaxy.components()[0].density_disk().subrnodes()
    np.testing.assert_allclose(
        table['radius'], subrnodes + tail_radii(subrnodes))
    np.testing.assert_allclose(
        table['radius_kpc'], table['radius'] * KPC_PER_ARCSEC)
    vcirc2 = sum(np.sign(table[f'vcirc_{name}']) * table[f'vcirc_{name}'] ** 2
                 for name in ('stars', 'gas', 'halo'))
    np.testing.assert_allclose(
        np.sign(table['vcirc']) * table['vcirc'] ** 2, vcirc2, rtol=1e-12)
    np.testing.assert_array_equal(table['vnewton'], table['vcirc'])
    np.testing.assert_allclose(table['vrot'], states[0].rotation['vpt_vt'])
    # 0 where the pressure exceeds the gravity: far in the tail, where
    # the density falls and the dispersion keeps its value at the last
    # ring
    np.testing.assert_allclose(
        table['vrot'] ** 2, np.maximum(vcirc2 + table['pressure'], 0),
        rtol=1e-9)


@pytest.mark.parametrize('vertical', [None, 'thin', 'sech2'])
def test_cell_masses_add_up(vertical):
    # The masses of the cells between spheres and latitudes add up to
    # the mass between the inner and the outer sphere: of a halo (of its
    # enclosed mass), and of a thin disk (in the cells next to its
    # plane) or a thick one (of its density)
    if vertical is None:
        component = dict(type='halo', name='c', profile=dict(
            type='nfw', parameterisation='density_radius'))
        params = dict(mass_c_log_rho=7, mass_c_rs=10)
    else:
        component = dict(type='disk', name='c', surface=dict(
            type='exponential'), vertical=dict(type=vertical))
        params = dict(mass_c_log_m=10, mass_c_rd=3, mass_c_hz=0.3)
    model = MassModel.load(dict(components=[component]))
    r_edges = np.geomspace(0.01, 200, 250)
    b_edges = np.pi / 2 * np.linspace(0, 1, 41) ** 2
    masses = model.cell_masses(r_edges, b_edges, params, CONTEXT)
    enclosed = model.enclosed_mass(r_edges[[0, -1]], params, CONTEXT)
    np.testing.assert_allclose(
        masses.sum(), enclosed[1] - enclosed[0], rtol=1e-4)
    if vertical == 'thin':
        assert np.all(masses[:, 1:] == 0)
