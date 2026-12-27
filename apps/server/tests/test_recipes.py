"""
Tests for the recipes of fits as files that run on another computer.
"""

import io
import pathlib
import shlex
import zipfile

import numpy as np
import pytest
import ruamel.yaml
from astropy.io import fits
from fastapi.testclient import TestClient

import gbkfit.setup
from gbkfit_server.api import create_app
from gbkfit_server.services.executors import LocalExecutor
from gbkfit_server.services.recipes import Recipes
from gbkfit_server.services.server import Server
from gbkfit_server.services.workspace import Workspace


yaml = ruamel.yaml.YAML(typ='safe')


@pytest.fixture
def fitted(root, setup):
    """
    The setup of the project with data: a map in the project, and its
    errors in a file of the same name elsewhere.
    """
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CDELT1=-1 / 3600, CUNIT1='deg', CRVAL1=10.0,
        CRPIX1=8.5, CTYPE2='DEC--TAN', CDELT2=1 / 3600, CUNIT2='deg',
        CRVAL2=-30.0, CRPIX2=6.5))
    image = np.random.default_rng(1).normal(1, 0.1, (12, 16))
    files = {
        'study/data/map.fits': image, 'errors/map.fits': np.full_like(image, 2)}
    for name, values in files.items():
        path = pathlib.Path(root, name)
        path.parent.mkdir(exist_ok=True)
        fits.writeto(path, values.astype(np.float32), header)
    study = pathlib.Path(root, 'study')
    (study / 'datasets').mkdir(exist_ok=True)
    yaml.dump(dict(
        type='pixel_brightness', data='data/map.fits',
        error=str(pathlib.Path(root, 'errors/map.fits')),
        mask=dict(file='data/map.fits', hdu=0)), study / 'datasets/map.yaml')
    path = pathlib.Path(root, setup)
    yaml.dump(yaml.load(path) | dict(
        datasets=['map'], fitter=dict(type='scipy.least_squares')), path)
    return setup


@pytest.fixture
def client(root):
    """A client of a server of the workspace, with the token."""
    app = create_app(Server(root, LocalExecutor()), 'secret', {})
    with TestClient(app, headers=dict(authorization='Bearer secret')) \
            as client:
        yield client


def chi2_of(filename):
    """The chi-square of a setup file at the starts of its fit."""
    setup = gbkfit.setup.load(str(filename))
    return setup.objective().chi2(setup.params().evaluate())


def test_the_command_of_a_recipe_runs_in_a_shell(root, fitted):
    # Its name with a space is one word there
    path = pathlib.Path(root, fitted)
    named = path.rename(path.with_name('rings as barolo.yaml'))
    recipe = Recipes(Workspace(root)).recipe(
        str(named.relative_to(root)))
    assert shlex.split(recipe.command) == [
        'gbkfit-cli', 'fit', 'rings as barolo.yaml']
    assert recipe.text.startswith(
        f'# Runs in this folder with: {recipe.command}\n')


def test_a_recipe_has_the_files_it_names(root, fitted):
    recipe = Recipes(Workspace(root)).recipe(fitted)
    assert recipe.name == 'disk'
    # Two files of one name, one of them named twice
    assert [(file.name, file.path) for file in recipe.files] == [
        ('data/map.fits', f'{root}/study/data/map.fits'),
        ('data/2/map.fits', f'{root}/errors/map.fits')]
    config = yaml.load(recipe.text)
    assert 'driver' not in config
    assert config['datasets'][0] | {} == dict(
        type='pixel_brightness', data='data/map.fits',
        error='data/2/map.fits', mask=dict(file='data/map.fits', hdu=0))


def test_an_exported_recipe_runs_elsewhere(
        client, root, fitted, tmp_path_factory):
    info = client.get(f'/api/v1/recipes/{fitted}').json()
    response = client.get(f'/api/v1/recipe-zips/{fitted}')
    alone = client.get(
        f'/api/v1/recipe-zips/{fitted}', params=dict(files=False))
    names = ['data/map.fits', 'data/2/map.fits']
    assert [file['name'] for file in info['files']] == names
    assert 'disk.zip' in response.headers['content-disposition']
    assert int(response.headers['content-length']) == len(response.content)
    assert zipfile.ZipFile(io.BytesIO(alone.content)).namelist() == [
        'disk/disk.yaml']
    elsewhere = tmp_path_factory.mktemp('elsewhere')
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert archive.namelist() == [
            'disk/disk.yaml', *(f'disk/{name}' for name in names)]
        archive.extractall(elsewhere)
    assert chi2_of(elsewhere / 'disk/disk.yaml') \
        == chi2_of(pathlib.Path(root, fitted)) > 0


def test_a_recipe_of_a_missing_file_is_not_exported(client, root, fitted):
    pathlib.Path(root, 'study/data/map.fits').unlink()
    response = client.get(f'/api/v1/recipes/{fitted}')
    assert response.status_code == 404
    assert "'data/map.fits', which is missing" in response.json()['detail']
