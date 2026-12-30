"""
Functions that write files of projects for the tests: data, datasets,
runs, and a project in an older format. Also a galaxy to render.
"""

import os
import pathlib

import numpy as np
import ruamel.yaml
from astropy.io import fits

import gbkfit.outputs
import gbkfit.setup
from gbkfit.config import FORMAT_VERSION


yaml = ruamel.yaml.YAML(typ='safe')

# The reference values and pixels of the sky axes of a FITS header.
# GBKFIT never uses the FITS defaults for them, so every header needs
# them.
SKY_REFERENCES = dict(CRVAL1=10.0, CRPIX1=1.0, CRVAL2=-30.0, CRPIX2=1.0)


def age(path, when=0):
    """
    Set the time at which a file was written (s), by default long ago.
    """
    os.utime(path, (when, when))


def write_data(root):
    """
    Write an image of 6 x 5 pixels of 1 arcsec (data/map.fits), and a
    dataset of the image with errors of 0.1 (datasets/map.yaml).
    """
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CDELT1=-1 / 3600, CUNIT1='deg',
        CTYPE2='DEC--TAN', CDELT2=1 / 3600, CUNIT2='deg') | SKY_REFERENCES)
    pathlib.Path(root, 'study/data').mkdir(exist_ok=True)
    fits.writeto(
        pathlib.Path(root, 'study/data/map.fits'),
        np.ones((5, 6), np.float32), header, overwrite=True)
    pathlib.Path(root, 'study/datasets').mkdir(exist_ok=True)
    pathlib.Path(root, 'study/datasets/map.yaml').write_text(
        'type: pixel_brightness\ndata: data/map.fits\nerror: 0.1\n',
        encoding='utf-8')


def make_fittable(root):
    """Add to the setup of the project what a fit needs."""
    write_data(root)
    path = pathlib.Path(root, 'study/setups/disk.yaml')
    setup = yaml.load(path.read_text(encoding='utf-8'))
    yaml.dump(setup | dict(
        datasets='map',
        fitter=dict(type='scipy.least_squares')), path)


def write_cube(root, name, values, **header):
    """
    Write a cube to the data of the project, and return its path in the
    project. The pixels are 1 arcsec wide, x increases to the west, and
    the middle pixel is the reference pixel. `header` has the cards of
    the spectral axis.
    """
    _, ny, nx = values.shape
    cards = dict(
        CTYPE1='RA---TAN', CRVAL1=10.0, CRPIX1=(nx + 1) / 2,
        CDELT1=-1 / 3600, CUNIT1='deg',
        CTYPE2='DEC--TAN', CRVAL2=-30.0, CRPIX2=(ny + 1) / 2,
        CDELT2=1 / 3600, CUNIT2='deg')
    pathlib.Path(root, 'study/data').mkdir(exist_ok=True)
    fits.writeto(
        pathlib.Path(root, 'study/data', name),
        values.astype(np.float32), fits.Header(cards | header))
    return f'data/{name}'


def write_run(root, name, datasets=()):
    """
    Write a run of the project, and return it. `name` is the folder of
    the run in runs/, e.g. 'disk/1', and `datasets` are paths of files
    in the project. The files of the run say in which folder it ran.
    """
    path = pathlib.Path(root, 'study/runs', name)
    up = os.path.relpath(pathlib.Path(root, 'study'), path)
    with gbkfit.outputs.create(str(path), 'fit') as writer:
        writer.write('config.yaml', 'config', dict(root=up, galaxies=[]))
        writer.write('fit/best.yaml', 'best_config', dict(root=f'../{up}'))
        writer.write('setup.json', 'setup', dict(
            project=up, file='setups/disk.yaml', datasets=list(datasets)))
    return path


def write_run_of(root, setup, number, **changes):
    """
    Write a run of a setup as the setup is saved now, with changes of
    its configuration. Return the folder of the run, relative to the
    workspace.
    """
    path = f'study/runs/{setup}/{number}'
    folder = pathlib.Path(root, path)
    read = gbkfit.setup.read_config(
        str(pathlib.Path(root, f'study/setups/{setup}.yaml')))
    study = os.path.relpath(pathlib.Path(root, 'study'), folder)
    with gbkfit.outputs.create(str(folder), 'fit') as writer:
        writer.write('config.yaml', 'config', read.config | dict(
            version=FORMAT_VERSION, root=study) | changes)
        writer.write('setup.json', 'setup', dict(
            project=study, **read.sources.to_dict()))
    return path


def write_pair(root):
    """
    Write a run with a best fit of two galaxies in one image, 'east' and
    'west'. They are gas disks that rotate at 100 and 200 km/s. Return
    the folder of the run, relative to the workspace.
    """
    values = dict(
        ypos=0, posa=30, incl=60, rpt_s=1, vsys=0, vpt_rt=0.1, dpt_a=10)
    path = 'study/runs/pair/1'
    with gbkfit.outputs.create(str(pathlib.Path(root, path)), 'fit') as writer:
        writer.write('fit/restart.yaml', 'restart_config', dict(
            version=FORMAT_VERSION, driver=dict(type='host'),
            galaxies=[dict(name=name, components=[dict(
                type='line_thin_disk', loose=False, tilted=False,
                rnodes=list(range(5)), rptraits=dict(type='exponential'),
                vptraits=dict(type='arctan', direction='tan'),
                dptraits=dict(type='uniform'))])
                for name in ('east', 'west')],
            observations=[dict(
                type='pixel_brightness', size=[24, 16],
                tracer=dict(type='lines'))],
            params=dict(properties={
                f'{name}_{key}': value
                for name, own in (
                    ('east', dict(xpos=-6, rpt_a=1, vpt_vt=100)),
                    ('west', dict(xpos=6, rpt_a=3, vpt_vt=200)))
                for key, value in (values | own).items()})))
    return path


def make_older(root):
    """
    Turn the project into one of version 31 of the format, with a galaxy
    of that version: its clouds have no type.
    """
    study = pathlib.Path(root, 'study')
    marker = study / 'gbkfit-project.yaml'
    yaml.dump(yaml.load(marker) | dict(version=31), marker)
    yaml.dump(dict(components=[dict(
        type='line_thick_disk', rnodes=[0, 1, 2],
        rptraits=dict(type='exponential'),
        rhtraits=dict(type='sech2', zmax=2),
        vptraits=dict(type='arctan', direction='tan'),
        dptraits=dict(type='uniform'), clouds=dict(cflux=0.01))]),
        study / 'galaxies/cloudy.yaml')


# A rotating disk of gas, and a disk of stars seen in a band
RENDERED = dict(components=[
    dict(type='line_thin_disk', name='gas', rnodes=dict(max=10, sep=2),
         rptraits=dict(type='exponential'),
         vptraits=dict(type='arctan', direction='tan'),
         dptraits=dict(type='uniform')),
    dict(type='continuum_thin_disk', name='stars', rnodes=[0, 2, 4, 6, 8],
         rptraits=dict(type='exponential'))])
