"""
Masses for the tests: disks, spheroids and halos of simple parameters,
and galaxies that rotate in them.
"""

import copy

import astropy.cosmology

import gbkfit.cosmology
from gbkfit.grid import SpectralAxis
from gbkfit.model import galaxy_parser
from gbkfit.model.distance import KPC_PER_ARCSEC_MPC
from gbkfit.model.mass import (
    Halo, HaloProfile, MassDisk, MassModel, MassSpheroid, Overdensity,
    ProfileBurkert, ProfileCoreNFW, ProfileDekelZhao, ProfileEinasto,
    ProfileNFW, ProfileNodewiseHalo, ProfilePseudoIsothermal, ProfileSersic,
    ProfileTruncatedNFW, ProfileZhao, SurfaceExponential, VerticalExponential,
    VerticalGauss, VerticalSech, VerticalSech2, VerticalThin,
    mass_component_parser)
from gbkfit.model.mass.base import MassContext
from gbkfit.observation import ObservationGroup, ObservationPixelSpectra
from gbkfit.params import ParamSpace


# The gravitational constant (kpc (km/s)^2 / Msun)
G = 4.30091727e-6


# The epoch of Planck 2018 at z = 0
CONTEXT = MassContext(
    critical_density=astropy.cosmology.Planck18.critical_density0.to_value(
        'solMass / kpc3'),
    omega_m=astropy.cosmology.Planck18.Om0,
    ricci_scalar=gbkfit.cosmology.DEFAULT.ricci_scalar(0.0),
    ricci_scalar_today=gbkfit.cosmology.DEFAULT.ricci_scalar(0.0))


# The vertical laws, by type
LAWS = dict(
    thin=VerticalThin, exponential=VerticalExponential, sech2=VerticalSech2,
    sech=VerticalSech,
    gauss=VerticalGauss)


def exponential_disk(vertical='thin'):
    """An exponential mass disk of a vertical law."""
    return MassDisk('d', SurfaceExponential(), LAWS[vertical]())


# The density of the overdensity 200c (that of halos by default) at the
# epoch of CONTEXT
DENSITY_200C = Overdensity('200c').density(CONTEXT)


def at(profile, params):
    """
    The sphere of a profile at the values of its parameters: of a halo
    (see HaloProfile.at) of the overdensity 200c, or of a spheroid.
    """
    if isinstance(profile, HaloProfile):
        return profile.at(params, DENSITY_200C)
    return profile.at(params)


def spheroid(profile, shape=None):
    """The mass spheroid of a profile: a halo, or a MassSpheroid."""
    kind = Halo if isinstance(profile, HaloProfile) else MassSpheroid
    return kind('s', profile, shape=shape)


SPHERES = [
    (ProfileNFW('density_radius'), dict(log_rho=7, rs=10)),
    (ProfileBurkert('density_radius'), dict(log_rho=7.5, rs=4)),
    (ProfilePseudoIsothermal('density_radius'), dict(log_rho=7.5, rs=2)),
    (ProfileEinasto('density_radius'), dict(log_rho=6.5, rs=15, alpha=0.17)),
    (ProfileZhao('density_radius'),
     dict(log_rho=6.5, rs=8, alpha=2, beta=4, gamma=0.5)),
    (ProfileDekelZhao('density_radius'), dict(log_rho=7, rs=5, gamma=0.5)),
    (ProfileDekelZhao('density_radius'), dict(log_rho=7, rs=5, gamma=1.5)),
    (ProfileSersic(), dict(log_m=10, re=1.5, n=0.6)),
    (ProfileSersic(), dict(log_m=10, re=1.5, n=4)),
    (ProfileCoreNFW('density_radius'), dict(log_rho=7, rs=10, rc=1.5, n=0.8)),
    (ProfileTruncatedNFW('density_radius'), dict(log_rho=7, rs=10, rt=30)),
    (ProfileNodewiseHalo([0.5, 2, 8, 30]), dict(log_rho=[8.5, 7.6, 6.5, 5]))]


# Baryons that halos respond to: a thin exponential disk and a bulge
BARYONS = [
    dict(type='disk', name='stars', surface=dict(type='exponential'),
         vertical=dict(type='thin')),
    dict(type='spheroid', name='bulge', profile=dict(type='sersic'))]


BARYON_VALUES = dict(
    mass_stars_log_m=10.6, mass_stars_rd=3, mass_bulge_log_m=10,
    mass_bulge_re=1, mass_bulge_n=4)


def responding_halo(**options):
    """The configuration of an NFW halo that responds to BARYONS."""
    return dict(
        type='halo', name='halo', profile=dict(type='nfw'),
        baryons=['stars', 'bulge']) | options


MASS = [
    dict(type='disk', name='stars', surface=dict(type='exponential'),
         vertical=dict(type='thin')),
    dict(type='disk', name='gas',
         surface=dict(type='nodewise', nodes=[0.0, 0.3, 0.6, 1.2]),
         vertical=dict(type='thin')),
    dict(type='halo', name='halo', profile=dict(
        type='pseudo_isothermal', parameterisation='density_radius'),
        overdensity='200c', shape=dict(type='sphere'))]


DISTANCE = dict(type='parameter')


MASS_PROPERTIES = dict(
    distance=10, mass_stars_log_m=10.5, mass_stars_rd=0.5,
    mass_gas_log_sigma=[8, 7.8, 7.5], mass_halo_log_rho=8, mass_halo_rs=1)


DISK = dict(
    rnodes=list(range(0, 21, 2)), rstep=0.5,
    rptraits=dict(type='exponential'),
    dptraits=dict(type='uniform'))


DISK_PROPERTIES = dict(
    xpos=0, ypos=0, posa=30, incl=60, vsys=0, rpt_a=1, rpt_s=4, dpt_a=15)


# The options of a thin disk whose thickness its own gravity sets: its
# vertical equilibrium 'sheet', which it does not draw, gives its jeans
# pressure support the density at its midplane, S / (2 z0), of its
# surface density S (that of its fluid, if it has one) and z0 = sigma^2
# / (pi G Sigma), Sigma that of its fluid (or of the mass disks that
# follow it): rho ~ S^2 / sigma^2, where Sigma ~ S
SHEET = dict(
    type='line_thin_disk',
    rhtraits=dict(type='equilibrium', gravity='sheet'),
    pressure_support=dict(type='jeans'))


def with_traits(component, **traits):
    """
    The configuration of a disk component with the given traits of its
    density (rptraits, rhtraits) and kinematics (vptraits, dptraits)
    instead of its own: a thick disk if its density has height traits, a
    thin one if not.
    """
    component = component | traits
    return component | dict(
        type='line_thick_disk' if 'rhtraits' in component
        else 'line_thin_disk')


def disk_galaxy(
        disk_type, vptraits, mass=None, distance=None, thick=False,
        **options):
    """
    A galaxy of a disk (DISK) of the given type, velocity polar traits
    and options (e.g. its pressure support), thick (of sech2 height
    traits) if thick, with the given mass and distance.
    """
    disk = with_traits(DISK, vptraits=vptraits)
    if thick:
        disk = with_traits(disk, rhtraits=dict(type='sech2', zmax=8))
    if disk_type == 'clouds':
        disk |= dict(clouds=dict(type='fixed_count', nclouds=9000))
    info = dict(components=[disk | options])
    if mass is not None:
        info |= dict(mass=copy.deepcopy(mass))
    if distance is not None:
        info |= dict(distance=copy.deepcopy(distance))
    return galaxy_parser.load(info)


def mass_model(mass):
    """The mass model of the given mass components."""
    return MassModel(mass_component_parser.load(copy.deepcopy(mass)))


def evaluate(driver, galaxy, properties, out_extra=None):
    """
    Evaluate a spectral cube of a galaxy (on a depth axis if it is
    thick), with extra outputs if given.
    """
    group = ObservationGroup([galaxy], [ObservationPixelSpectra(
        size=(32, 32), step=(1, 1),
        spectral=SpectralAxis(
            size=51, step=10, convention='relativistic'))])
    params = ParamSpace.from_properties(group.pdescs(), properties)
    return group.plan(driver).model_h(
        params.evaluate(), out_extra)[0]['spectra'].data


# The length of an arcsec at the distance of DISTANCE (10 Mpc)
KPC_PER_ARCSEC = 10 * KPC_PER_ARCSEC_MPC
