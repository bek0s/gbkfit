"""
Configurations of whole setups for the tests.
"""

import numpy as np
from astropy.io import fits

import gbkfit
from gbkfit.config import FORMAT_VERSION
from gbkfit.driver import DriverHost
from gbkfit.setup import _config


GALAXY = dict(components=[dict(
    type='continuum_thin_disk',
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


def noisy_image(path, seed=1, size=(8, 8)):
    """
    Write an image of values of noise of errors 0.1, of a size (x, y),
    and return its dataset.
    """
    rng = np.random.default_rng(seed)
    fits.writeto(path, rng.normal(0, 0.1, size[::-1]))
    return dict(type='pixel_brightness', data=path.name, error=0.1)


def load_plan(galaxy=GALAXY, **sections):
    """
    The plan of the ObservationGroup of a galaxy (GALAXY by default) and
    the sections of a configuration, on its drivers.
    """
    cfg = dict(galaxies=[galaxy]) | sections
    group, _ = _config._load_observation_group(cfg)
    return group.plan(*_config._load_placement(
        cfg, group, _config._load_drivers(cfg), DriverHost()))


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


def describe_problems(**sections):
    """The problems of the description of a configuration of GALAXY."""
    config = dict(
        version=VERSION, galaxies=[GALAXY], observations=[observation()],
        params=PARAMS) | sections
    return [(p.severity, p.path, p.message)
            for p in gbkfit.describe(config).problems]
