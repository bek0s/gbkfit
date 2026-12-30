"""Recipes that are exported to run on another computer."""

import io
import pathlib
import shlex
import zipfile

import numpy as np
import pytest
import ruamel.yaml
from astropy.io import fits

import gbkfit.setup
from gbkfit_server.recipes.exports import export_recipe
from gbkfit_server.workspace.workspace import Workspace


yaml = ruamel.yaml.YAML(typ='safe')


@pytest.fixture
def fitted(root, setup):
    """
    The setup of the project with data. The map is in the project. Its
    errors are in a file with the same name outside the project.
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


def chi2_of(filename):
    """Return the chi-square of a setup file at its start values."""
    setup = gbkfit.setup.load(str(filename))
    return setup.objective().chi2(setup.params().evaluate())


def test_the_command_of_a_recipe_runs_in_a_shell(root, fitted):
    # A file name with a space must be one word for the shell
    path = pathlib.Path(root, fitted)
    named = path.rename(path.with_name('rings as barolo.yaml'))
    recipe = export_recipe(Workspace(root), 'study', named.stem)
    assert shlex.split(recipe.command) == [
        'gbkfit-cli', 'fit', 'rings as barolo.yaml']
    assert recipe.text.startswith(
        f'# Runs in this folder with: {recipe.command}\n')


def test_a_recipe_has_the_files_it_names(root, fitted):
    recipe = export_recipe(Workspace(root), 'study', 'disk')
    assert recipe.name == 'disk'
    # Two files have the same name, and one of them is used twice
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
    def get(path, **asked):
        return client.get(
            f'/api/v1/{path}/disk', params=dict(project='study', **asked))

    info = get('exports').json()
    response = get('export-files')
    alone = get('export-files', with_data=False)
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
    response = client.get(
        '/api/v1/exports/disk', params=dict(project='study'))
    assert response.status_code == 422
    [problem] = response.json()['problems']
    assert problem['path'] == ['datasets', 0, 'data']
    assert problem['message'] == "no file 'data/map.fits'"
