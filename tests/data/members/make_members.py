"""
Make the member cases of this directory, and their reference values.

A member case is the smallest configuration that makes a model with one
member of one family of the catalogue (see gbkfit.catalogue; e.g. the
PSF moffat, or the halo profile burkert), in a base that is the same for
every member of its family: a small galaxy and observation (see SLOTS),
the member as it starts in a new configuration (see start_config), the
parameters at the typical values of their descriptions
(see default_values), and nothing else. Its reference values are
summaries of its model on the host (see make_golden.summary): a change
of the code that changes the model of a member fails that member's case
alone.

The golden cases (tests/data/golden) check combinations end to end, with
data and an objective; these check the members one by one. Together they
cover the catalogue: test_members.py checks that every member is in a
member case or a golden case, or is listed in NO_CASE with the reason
and the tests that cover it instead.

test_members.py computes the values again on each driver and compares
them with the references, at the tolerances of the golden cases
(make_golden.TOLERANCES).

Usage:

    python make_members.py values [--driver NAME] [FAMILY ...]
    python make_members.py list

'values' writes the reference values of the cases of the families (all
by default) with the current code: for new cases, or after a change that
changes models on purpose, which its commit says. They are those of the
host, but for the cases that keep their own for each driver
(see Case.per_driver). 'list' prints the cases. draw_members.py draws
their models, to look at.
"""

import argparse
import copy
import dataclasses
import importlib.util
import json
import pathlib
import sys
import tempfile
from collections.abc import Callable
from typing import Any

import numpy as np


HERE = pathlib.Path(__file__).parent
REFERENCES = HERE / 'references'


def _load_make_golden():
    """Import make_golden.py of the golden cases (not in a package)."""
    spec = importlib.util.spec_from_file_location(
        'make_golden', HERE.parent / 'golden' / 'make_golden.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


make_golden = _load_make_golden()


@dataclasses.dataclass(frozen=True)
class Case:
    """
    A member case.

    Attributes
    ----------
    family, member : str
        The family and the type of the member it checks.
    config : dict
        Its configuration: the sections galaxies, observations and any
        other, without version, driver, root and params (see values).
    params : dict
        Values of parameters over their typical ones (e.g. a mass large
        enough to move the gas).
    files : callable or None
        Writes the files that the configuration names into a folder, its
        root (e.g. the image of a PSF), if it names any.
    per_driver : str or None
        Why each driver has reference values of its own, if it has: its
        drivers differ beyond their tolerance by design.
    """
    family: str
    member: str
    config: dict[str, Any]
    params: dict[str, Any] = dataclasses.field(default_factory=dict)
    files: Callable[[pathlib.Path], None] | None = None
    per_driver: str | None = None

    @property
    def name(self) -> str:
        return f'{self.family}.{self.member}'


# --- The bases
# -------------------------------------------------------------

# The nodes of the disks of the bases: few, for small cases
_RNODES = dict(max=10, sep=2)

# The observations of the bases: a cube of lines and an image, small
_CUBE = dict(
    type='pixel_spectra', size=[20, 20], step=[1, 1],
    spectral=dict(size=24, step=20, convention='radio'))
_IMAGE = dict(type='pixel_brightness', size=[20, 20], step=[1, 1])

# Values of the parameters of the bases over their typical ones, which
# are of a disk of about a pixel (a scale length of 1 arcsec and a
# height of 0.2), whose shapes would hardly show: by the end of their
# names (those of named components are prefixed), each where a case has
# it
_BASE_PARAMS = {'rpt_s': 4.0, 'rht_s': 1.0, 'vpt_rt': 3.0, 'dpt_s': 4.0}

# The distance of the galaxies of the bases that have a mass (Mpc): the
# gas then reaches some 2.4 kpc, where their masses differ
_MASS_DISTANCE = 50.0


def start(family: str, member: str) -> dict[str, Any]:
    """
    Return the configuration that a new member of a family starts with
    (see gbkfit.config.start_config).
    """
    import gbkfit
    from gbkfit.config import start_config
    for item in gbkfit.catalogue()[family].members:
        if item.type == member:
            return start_config(item.cls)
    raise KeyError(f"{family} has no member {member!r}")


def _component(member: str, **options: Any) -> dict[str, Any]:
    """
    A component as it starts, with the nodes of the bases, and options.
    """
    info = start('component', member)
    if 'rnodes' in info:
        info['rnodes'] = dict(_RNODES)
    return info | options


def _line_disk(**options: Any) -> dict[str, Any]:
    """The thick disk of lines of the bases, with options."""
    return _component('line_thick_disk', **options)


def _seen(
        components: list[dict[str, Any]], observation: dict[str, Any],
        **galaxy: Any
) -> dict[str, Any]:
    """
    A galaxy of components seen by one observation; at a distance that
    is a parameter, if it has a mass (whose lengths are in kpc).
    """
    if 'mass' in galaxy and 'distance' not in galaxy:
        galaxy |= dict(distance=dict(type='parameter'))
    return dict(
        galaxies=[dict(components=components) | galaxy],
        observations=[copy.deepcopy(observation)])


def _with_instrument(observation: dict, **parts: Any) -> dict[str, Any]:
    """An observation with parts of its instrument."""
    return copy.deepcopy(observation) | dict(instrument=parts)


# --- The slots of the families
# ---------------------------------------------

def _trait_slot(option: str) -> Callable[[dict], dict]:
    """
    The slot of a family of traits: the option of the disk of lines.
    """
    def slot(info: dict) -> dict:
        return _seen([_line_disk(**{option: [info]})], _CUBE)
    return slot


def _mass_slot(mass: Callable[[dict], list[dict]]) -> Callable[[dict], dict]:
    """
    The slot of a family of the mass model: the gas of the disk of lines
    rotates in the mass that the member gives (mass(info)).
    """
    def slot(info: dict) -> dict:
        return _seen(
            [_line_disk(name='gas', vptraits=[dict(type='mass')])], _CUBE,
            mass=mass(info))
    return slot


def _component_slot(info: dict) -> dict:
    """
    The slot of the components: the component, seen as its light is
    (lines in a cube, continuum in an image), dust in front of a disk of
    continuum.
    """
    member = info['type']
    if 'rnodes' in info:
        info = info | dict(rnodes=dict(_RNODES))
    if member.startswith('line_'):
        return _seen([info], _CUBE)
    if member.startswith('continuum_'):
        return _seen([info], _IMAGE)
    return _seen(
        [_component('continuum_thick_disk', name='stars'),
         info | dict(name='dust')], _IMAGE)


def _tracer_slot(info: dict) -> dict:
    """
    The slot of the tracers: a disk of their light (lines for lines;
    continuum, of stars that move, for the continuum and its LOSVD), in
    the observation that it fits (a cube, an image for the continuum).
    """
    if info['type'] == 'lines':
        return _seen([_line_disk()], _CUBE | dict(tracer=info))
    stars = _component(
        'continuum_thick_disk', vptraits=[start('vpt', 'arctan')],
        dptraits=[start('dpt', 'uniform')])
    observation = _IMAGE if info['type'] == 'continuum' else _CUBE
    return _seen([stars], observation | dict(tracer=info))


def _disk_mass(name: str = 'disk', **options: Any) -> dict[str, Any]:
    """The mass of a disk, as it starts, named."""
    return start('mass_component', 'disk') | dict(name=name) | options


def _jeans_stars(member: str, **options: Any) -> dict[str, Any]:
    """
    The configuration of a spheroid of stars whose kinematics are of the
    gravity of their own mass (Jeans), seen as their light is.
    """
    info = _component(member, name='stars', **options)
    return _seen(
        [info], _CUBE if member.startswith('line_')
        else _CUBE | dict(tracer=dict(type='losvd')),
        mass=[dict(type='traced_spheroid', name='stars', component='stars')],
        distance=dict(type='parameter'))


def _named(name: str, info: dict) -> list[dict[str, Any]]:
    """A mass component, named."""
    return [info | dict(name=name)]


# The density traits that change another density (a harmonic, a
# distortion, a spiral, blobs): alone, a disk of them has no light, so
# they go with an exponential one
_DENSITY_CHANGES = (
    'mixture_exponential', 'mixture_gauss', 'mixture_ggauss',
    'mixture_moffat', 'nw_distortion', 'nw_harmonic', 'spiral')


def _with_density_base(info: dict) -> dict:
    """The disk of lines with an exponential density and the trait."""
    return _seen(
        [_line_disk(rptraits=[start('rpt', 'exponential'), info])], _CUBE)


def _write_psf_image(root: pathlib.Path) -> None:
    """
    Write psf.fits: a round Gaussian of 1.5 arcsec, on 9 x 9 pixels.
    """
    from astropy.io import fits
    x = np.arange(-4, 5)
    image = np.exp(-0.5 * (x[:, None] ** 2 + x[None, :] ** 2) / 1.5 ** 2)
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CUNIT1='deg', CDELT1=-1 / 3600, CRPIX1=5,
        CRVAL1=0.0, CTYPE2='DEC--TAN', CUNIT2='deg', CDELT2=1 / 3600,
        CRPIX2=5, CRVAL2=0.0))
    fits.writeto(root / 'psf.fits', image, header)


def _write_lsf_profile(root: pathlib.Path) -> None:
    """Write lsf.fits: a Gaussian of 40 km/s, in steps of 5 km/s."""
    from astropy.io import fits
    x = np.arange(-24, 25) * 5.0
    header = fits.Header(dict(
        CTYPE1='VRAD', CUNIT1='km/s', CDELT1=5.0, CRPIX1=25, CRVAL1=0.0))
    fits.writeto(root / 'lsf.fits', np.exp(-0.5 * (x / 40) ** 2), header)


def _write_beam_image(root: pathlib.Path) -> None:
    """Write beam.fits: a Gaussian primary beam of 30 arcsec, 1 to 0."""
    from astropy.io import fits
    x = np.arange(-20, 21)
    r2 = x[:, None] ** 2 + x[None, :] ** 2
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CUNIT1='deg', CDELT1=-1 / 3600, CRPIX1=21,
        CRVAL1=0.0, CTYPE2='DEC--TAN', CUNIT2='deg', CDELT2=1 / 3600,
        CRPIX2=21, CRVAL2=0.0))
    fits.writeto(root / 'beam.fits', np.exp(-4 * np.log(2) * r2 / 30 ** 2),
                 header)


def _write_particles(root: pathlib.Path) -> None:
    """
    Write particles.npz: 300 particles of an exponential disk of scale
    2 arcsec, rotating at 150 km/s (2 / pi) atan(R / 1.5), of fluxes
    0.05.
    """
    rng = np.random.default_rng(3)
    radius = rng.gamma(2, 2.0, 300)
    theta = rng.uniform(0, 2 * np.pi, radius.size)
    speed = 150 * 2 / np.pi * np.arctan(radius / 1.5)
    columns = dict(
        x=radius * np.cos(theta), y=radius * np.sin(theta),
        z=rng.normal(0, 0.3, radius.size),
        vx=-speed * np.sin(theta), vy=speed * np.cos(theta),
        vz=np.zeros(radius.size), flux=np.full(radius.size, 0.05))
    np.savez(root / 'particles.npz',
             **{key: value.astype(np.float32) for key, value in columns.items()})


def _write_user_mass(root: pathlib.Path) -> None:
    """Write mass.py: a squared circular speed v0^2 R / (R + 2 kpc)."""
    (root / 'mass.py').write_text(
        "def vcirc2(R, params):\n"
        "    return params['v0'] ** 2 * R / (R + 2)\n")


# The options that members need over those they start with (e.g. a
# width that has no default)
OPTIONS: dict[str, dict[str, Any]] = {
    # PSFs of 3 pixels, whose shapes show; they start at 1
    'psf.gauss': dict(fwhm=3),
    'psf.ggauss': dict(fwhm=3, beta=1.3),
    'psf.moffat': dict(fwhm=3, beta=3),
    'psf.convolution': dict(psfs=[
        dict(type='gauss', fwhm=2), dict(type='moffat', fwhm=2.5, beta=3)]),
    'psf.sum': dict(
        psfs=[dict(type='gauss', fwhm=2), dict(type='gauss', fwhm=6)],
        weights=[0.7, 0.3]),
    'lsf.gauss': dict(fwhm='30 km/s'),
    'lsf.ggauss': dict(fwhm='30 km/s', beta=1.3),
    'lsf.lorentz': dict(fwhm='30 km/s'),
    'lsf.moffat': dict(fwhm='30 km/s', beta=3),
    'lsf.convolution': dict(lsfs=[
        dict(type='gauss', fwhm='20 km/s'), dict(type='hanning')]),
    'lsf.sum': dict(
        lsfs=[dict(type='gauss', fwhm='20 km/s'),
              dict(type='gauss', fwhm='60 km/s')],
        weights=[0.7, 0.3]),
    'lsf.profile': dict(file='lsf.fits'),
    'primary_beam.airy': dict(fwhm=30),
    'primary_beam.gauss': dict(fwhm=30),
    'primary_beam.image': dict(file='beam.fits'),
    'psf.image': dict(file='psf.fits'),
    'component.line_particles': dict(file='particles.npz'),
    'mass_component.table': dict(
        radii=dict(value=[1, 2, 4, 8, 16, 32], unit='kpc'),
        velocities=[60, 90, 110, 120, 125, 125]),
    'mass_component.traced_disk': dict(component='gas'),
    'disk_vertical.component': dict(component='gas'),
    'mass_component.user': dict(file='mass.py', func='vcirc2', params=['v0']),
    'cosmology.flat_lambda_cdm': dict(hubble_constant=70, omega_matter=0.3),
    'extinction_law.table': dict(
        wavelengths=[0.36, 0.44, 0.55, 0.65, 0.8],
        ratios=[2.0, 1.6, 1.0, 0.6, 0.3]),
    'weight_trait.azimuth_power': dict(power=2),
    'weight_trait.azimuth_range': dict(half_width=30),
}

# The files that members need, by case (see Case.files)
FILES: dict[str, Callable[[pathlib.Path], None]] = {
    'lsf.profile': _write_lsf_profile,
    'primary_beam.image': _write_beam_image,
    'psf.image': _write_psf_image,
    'component.line_particles': _write_particles,
    'mass_component.user': _write_user_mass,
}

# The cases whose members need a base other than their family's (a
# function of the configuration of the member, with its OPTIONS)
MEMBER_SLOTS: dict[str, Callable[[dict], dict]] = {
    **{f'rpt.{member}': _with_density_base for member in _DENSITY_CHANGES},
    'rht.equilibrium': lambda info: _seen(
        [_line_disk(rhtraits=[info])], _CUBE, mass=[_disk_mass()]),
    'vpt.mass': lambda info: _seen(
        [_line_disk(vptraits=[info])], _CUBE, mass=[_disk_mass()]),
    **{f'vpt.{member}': (lambda info: _seen(
        [_line_disk(vptraits=[start('vpt', 'arctan'), info])], _CUBE))
       for member in ('spiral', 'bar', 'nw_bar', 'nw_harmonic')},
    'vht.mass': lambda info: _seen(
        [_line_disk(vptraits=[dict(type='mass')], vhtraits=[info])], _CUBE,
        mass=[_disk_mass()]),
    'component.line_jeans_spheroid': lambda info: _jeans_stars(info['type']),
    'component.continuum_jeans_spheroid':
        lambda info: _jeans_stars(info['type']),
    'mass_component.traced_spheroid': lambda info: _seen(
        [_line_disk(name='gas', vptraits=[dict(type='mass')]),
         _component('continuum_spheroid', name='bulge')], _CUBE,
        mass=[info | dict(name='bulge', component='bulge')]),
    # Palatini gravity takes the density of every mass, which a thin
    # disk does not give
    'gravity.palatini': lambda info: _seen(
        [_line_disk(vptraits=[dict(type='mass')])], _CUBE,
        mass=[_disk_mass(vertical=dict(type='exponential'))], gravity=info),
    'distance.cosmological': lambda info: _seen(
        [_line_disk(vptraits=[dict(type='mass')])], _CUBE,
        mass=[_disk_mass()], distance=info, redshift=0.01),
}

# A falling profile on the nodes of the disks of the bases, for the
# nodewise traits (whose typical values are the same on every node, as
# the trait that is not nodewise)
_FALLING = [1.0, 0.8, 0.6, 0.4, 0.25, 0.1]
_RISING = [0.2, 0.5, 0.75, 0.9, 1.0, 1.05]

# Values of parameters that cases need over the typical ones, so that
# their member shows: the exponent of a generalised shape away from that
# of its special case (e.g. ggauss with b = 1 is the exponential); the
# amplitude of a change of another trait away from 0; nodewise values
# that vary; luminous masses whose ratio to their light makes them move
# the gas (the typical value is that of a unit of light)
PARAMS: dict[str, dict[str, Any]] = {
    'rpt.ggauss': {'rpt_b': 0.6},
    **{f'rpt.{member}': {'rpt2_a': [0.5], 'rpt2_s': [1.0]}
       for member in ('mixture_exponential', 'mixture_gauss',
                      'mixture_ggauss', 'mixture_moffat')},
    'rpt.nw_distortion': {'rpt2_a': [0.3] * 6, 'rpt2_p': [30.0] * 6},
    'rpt.nw_harmonic': {'rpt2_a': [0.3] * 6, 'rpt2_p': [30.0] * 6},
    'rpt.nw_uniform': {'rpt_a': _FALLING},
    'rht.ggauss': {'rht_b': 0.6},
    'rht.moffat': {'rht_b': 2.5},
    'vpt.bar': {'vpt2_p': 30.0, 'vpt2_v': 100.0},
    'vpt.nw_bar': {'vpt2_p': 30.0, 'vpt2_v': [150.0 * f for f in _RISING]},
    'vpt.nw_harmonic': {'vpt2_a': [20.0] * 6, 'vpt2_p': [30.0] * 6},
    'vpt.polyex': {'vpt_a': 0.1},
    'vpt.rix': {'vpt_b': 0.3},
    'vpt.courteau': {'vpt_b': 0.3},
    'vpt.nw_uniform': {'vpt_vt': [200.0 * f for f in _RISING]},
    'dpt.ggauss': {'dpt_b': 0.6},
    **{f'dpt.{member}': {'dpt_a': [15.0], 'dpt_s': [1.0]}
       for member in ('mixture_exponential', 'mixture_gauss',
                      'mixture_ggauss', 'mixture_moffat')},
    'dpt.nw_distortion': {'dpt_a': [5.0] * 6, 'dpt_p': [30.0] * 6},
    'dpt.nw_harmonic': {'dpt_a': [5.0] * 6, 'dpt_p': [30.0] * 6},
    'dpt.nw_uniform': {'dpt_a': [20.0 * f for f in _FALLING]},
    'zpt.nw_harmonic': {'zpt_a': [0.5] * 6, 'zpt_p': [30.0] * 6},
    'zpt.nw_uniform': {'zpt_a': [0.5 * f for f in _RISING]},
    'spt.nw_azrange': {'spt_s': [60.0, 70.0, 80.0, 90.0, 100.0, 110.0]},
    'halo_profile.truncated_nfw': {'mass_halo_rt': 1.0},
    # Dust thick enough to dim the stars well
    **{f'extinction_law.{member}': {'dust_rpt_a': 3.0}
       for member in ('calzetti', 'ccm', 'table')},
    # A light disk, of small accelerations, where gravities differ
    **{f'gravity.{member}': {'mass_disk_log_m': 9.0}
       for member in ('newton', 'mond')},
    'gravity.hu_sawicki': {'mass_disk_log_m': 9.0, 'gravity_log_fr0': -5.0},
    # Alpha in kpc^2: of order rd hz / 10, a tenth of the speed
    # squared
    'gravity.palatini': {'mass_disk_log_m': 9.0, 'gravity_alpha': 0.1},
    # A thick disk smaller than the gas, whose rotation then shows its
    # vertical law
    **{f'disk_vertical.{member}': {'mass_disk_rd': 1.0, 'mass_disk_hz': 0.5}
       for member in ('exponential', 'gauss', 'sech', 'sech2')},
    'halo_profile.zhao': {'mass_halo_alpha': 2.0, 'mass_halo_gamma': 0.5},
    'component.line_jeans_spheroid': {'mass_stars_upsilon': 1e10},
    'component.continuum_jeans_spheroid': {'mass_stars_upsilon': 1e10},
    'mass_component.traced_spheroid': {'mass_bulge_upsilon': 1e10},
    'jeans_anisotropy.formula': {'mass_stars_upsilon': 1e10, 'stars_beta': 0.3},
    'mass_component.traced_disk': {'mass_mass_upsilon': 1e10},
    'mass_component.user': {'mass_mass_v0': 250},
    # A ring within the gas, which rotates beyond it
    'disk_surface.gauss_ring': {
        'mass_disk_log_m': 10.0, 'mass_disk_r_peak': 1.0,
        'mass_disk_fwhm': 0.5},
    'disk_surface.nodewise': {'mass_disk_log_sigma': [9.0, 8.0, 7.0]},
    'halo_contraction.blumenthal86': {'mass_disk_log_m': 10.7, 'mass_disk_rd': 1.0},
    'halo_contraction.cautun20': {'mass_disk_log_m': 10.7, 'mass_disk_rd': 1.0},
    'halo_contraction.gnedin04': {'mass_disk_log_m': 10.7, 'mass_disk_rd': 1.0},
}

# The members that have no member case, and why: each is checked by the
# golden case or the tests named, whose configurations give the base it
# needs (test_members.py checks that the golden case covers it, or that
# the test file exists)
NO_CASE: dict[str, str] = {
    'component.continuum_orbit_spheroid':
        "seen by region moments only: golden stars_orbits",
    'component.continuum_particles':
        "needs a table of particles: golden points_particles_band",
    'rpt.image': "needs an image: golden image_light",
    'psf.images': "PSFs of the wavelengths of the light: "
                  "test_varying_psf_lsf.py",
    'lsf.profiles': "LSFs of the wavelengths of the light: "
                    "test_varying_psf_lsf.py",
}


# Each family whose members go into a model, and how a member goes into
# the base of its family (a function of the configuration of the member
# as it starts, which returns that of the case)
SLOTS: dict[str, Callable[[dict], dict]] = dict(
    rpt=_trait_slot('rptraits'),
    rht=_trait_slot('rhtraits'),
    vpt=_trait_slot('vptraits'),
    vht=_trait_slot('vhtraits'),
    dpt=_trait_slot('dptraits'),
    dht=_trait_slot('dhtraits'),
    zpt=_trait_slot('zptraits'),
    spt=_trait_slot('sptraits'),
    psf=lambda info: _seen(
        [_line_disk()], _with_instrument(_CUBE, psf=info)),
    lsf=lambda info: _seen(
        [_line_disk()], _with_instrument(_CUBE, lsf=info)),
    primary_beam=lambda info: _seen(
        [_line_disk()], _with_instrument(_CUBE, primary_beam=info)),
    component=_component_slot,
    light_profile=lambda info: _seen(
        [_component('line_spheroid', profile=info)], _CUBE),
    spheroid_shape=lambda info: _seen(
        [_component('line_spheroid', shape=info)], _CUBE),
    bar_shape=lambda info: _seen(
        [_component('line_thick_bar', shape=info)], _CUBE),
    pressure_support=lambda info: _seen(
        [_line_disk(pressure_support=info)], _CUBE),
    clouds=lambda info: _seen(
        [_line_disk(clouds=info)], _CUBE),
    point_kinematics=lambda info: _seen(
        [_component('line_point', kinematics=info)], _CUBE),
    extinction_law=lambda info: dict(
        _seen(
            [_component('continuum_thick_disk', name='stars',
                        bands=['sdss_r']),
             _component('dust_thick_disk', name='dust', law=info)],
            _IMAGE | dict(tracer=dict(type='continuum', band='sdss_r'))),
        bands=dict(sdss_r='6166 Angstrom')),
    mass_component=_mass_slot(lambda info: _named('mass', info)),
    halo_profile=_mass_slot(lambda info: _named(
        'halo', dict(type='halo', profile=info))),
    halo_contraction=_mass_slot(lambda info: [
        _disk_mass(),
        dict(type='halo', name='halo', profile=dict(type='nfw'),
             contraction=info, baryons=['disk'])]),
    disk_surface=_mass_slot(lambda info: [_disk_mass(surface=info)]),
    disk_vertical=_mass_slot(lambda info: [_disk_mass(vertical=info)]),
    spheroid_profile=_mass_slot(lambda info: _named(
        'bulge', dict(type='spheroid', profile=info))),
    gravity=lambda info: _seen(
        [_line_disk(vptraits=[dict(type='mass')])], _CUBE,
        mass=[_disk_mass()], gravity=info),
    distance=lambda info: _seen(
        [_line_disk(vptraits=[dict(type='mass')])], _CUBE,
        mass=[_disk_mass()], distance=info),
    cosmology=lambda info: dict(
        _seen([_line_disk(vptraits=[dict(type='mass')])], _CUBE,
              mass=[_disk_mass()], distance=dict(type='cosmological'),
              redshift=0.01),
        cosmology=info),
    tracer=lambda info: _tracer_slot(info),
    jeans_anisotropy=lambda info: _jeans_stars(
        'line_jeans_spheroid', anisotropy=info),
    weight_trait=lambda info: _seen(
        [_line_disk(name='gas')],
        _CUBE | dict(pixel_weights=dict(component='gas', traits=[info]))),
)


def cases() -> dict[str, Case]:
    """Return the member cases, by name (see SLOTS and MEMBER_SLOTS)."""
    import gbkfit
    found = {}
    catalogue = gbkfit.catalogue()
    for family, family_slot in SLOTS.items():
        for item in catalogue[family].members:
            name = f'{family}.{item.type}'
            if name in NO_CASE:
                continue
            info = start(family, item.type) | OPTIONS.get(name, {})
            config = MEMBER_SLOTS.get(name, family_slot)(info)
            found[name] = Case(
                family, item.type, config, PARAMS.get(name, {}),
                FILES.get(name))
    return found


# --- The reference values
# --------------------------------------------------

def models(case: Case, driver: str) -> list[dict[str, Any]]:
    """
    Return the model of each observation of a case on a driver, by the
    names of its items (e.g. 'spectra'; see ModelItem), at the typical
    values of the parameters (see default_values) but those of the case.

    Raises
    ------
    ValueError
        If the configuration of the case has problems.
    """
    import gbkfit
    from gbkfit.config import FORMAT_VERSION
    from gbkfit.params.pdescs import default_values
    with tempfile.TemporaryDirectory() as root:
        if case.files is not None:
            case.files(pathlib.Path(root))
        config = copy.deepcopy(case.config) | dict(
            version=FORMAT_VERSION, root=root, driver=dict(type=driver))
        # Described without values, for the descriptions of the
        # parameters: the problems of their missing values aside
        described = gbkfit.describe(config | dict(params=dict(properties={})))
        errors = [p for p in described.problems if p.severity == 'error'
                  and not (p.path and p.path[0] == 'params')]
        if errors or described.group is None:
            raise ValueError(f"{case.name}: " + '; '.join(
                f"{p.path}: {p.message}" for p in errors))
        properties = {
            name: value.tolist() if isinstance(value, np.ndarray) else value
            for name, value in default_values(
                described.group.pdescs()).items()}
        for name, value in list(properties.items()):
            for key, base in _BASE_PARAMS.items():
                if name == key or name.endswith(f'_{key}'):
                    properties[name] = [base] * len(value) \
                        if isinstance(value, list) else base
        if 'mass' in config['galaxies'][0] and 'distance' in properties:
            properties['distance'] = _MASS_DISTANCE
        config['params'] = dict(properties=properties | case.params)
        with gbkfit.load(config) as setup:
            return setup.group_plan().model_h(setup.params().evaluate())


def values(case: Case, driver: str) -> dict[str, Any]:
    """
    Return the values of a case on a driver: a summary of each part of
    each item of its models (see make_golden.summary).
    """
    return dict(model=[
        {key: {make_golden._PARTS[part]: make_golden.summary(array)
               for part, array in item._asdict().items()
               if array is not None}
         for key, item in model.items()}
        for model in models(case, driver)])


def tolerance(case: Case, driver: str) -> float:
    """
    Return the relative tolerance of the values of a case on a driver:
    that of the floating type of its observations (float32 by default;
    see make_golden.TOLERANCES).
    """
    dtypes = {obs.get('dtype', 'float32')
              for obs in case.config['observations']}
    return max(make_golden.TOLERANCES[(dtype, driver)] for dtype in dtypes)


def reference_file(family: str) -> pathlib.Path:
    """Return the file of the reference values of a family."""
    return REFERENCES / f'{family}.json'


def reference(case: Case, driver: str) -> Any:
    """
    Return the reference values of a case on a driver: its own, if the
    case keeps them (see Case.per_driver), or else those of the host;
    None if it has none.
    """
    file = reference_file(case.family)
    if not file.exists():
        return None
    with open(file, encoding='utf-8') as f:
        stored = json.load(f)
    key = f'{case.member}@{driver}' if case.per_driver else case.member
    return stored.get(key)


def write_values(family: str, drivers: tuple[str, ...]) -> None:
    """
    Write the reference values of the cases of a family: those of the
    host, and of each other driver of the cases that keep their own.
    """
    family_cases = [c for c in cases().values() if c.family == family]
    file = reference_file(family)
    stored = json.loads(file.read_text()) if file.exists() else {}
    for case in family_cases:
        stored[case.member] = values(case, 'host')
        if case.per_driver:
            for driver in drivers:
                stored[f'{case.member}@{driver}'] = values(case, driver)
    REFERENCES.mkdir(exist_ok=True)
    file.write_text(json.dumps(dict(sorted(stored.items())), indent=1) + '\n')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('command', choices=('values', 'list'))
    parser.add_argument('families', nargs='*')
    parser.add_argument('--driver', action='append', default=None)
    args = parser.parse_args()
    families = args.families or list(SLOTS)
    if args.command == 'list':
        for name in cases():
            if name.split('.')[0] in families:
                print(name)
        return
    for family in families:
        write_values(family, tuple(args.driver or ('host', 'cuda')))
        print(f"{family}: reference values written", file=sys.stderr)


if __name__ == '__main__':
    main()
