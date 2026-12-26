"""
Tests for projects (gbkfit.project): configurations name their pieces,
and the layers of their parameters merge in order.
"""

import concurrent.futures
import json
import os
from pathlib import Path

import numpy as np
import pytest
import ruamel.yaml

from gbkfit import project
from gbkfit.config import FORMAT_VERSION, ConfigError
from gbkfit.config.families import registered_families
from gbkfit.params import merge_layers


yaml = ruamel.yaml.YAML(typ='safe')

GALAXY = dict(components=[dict(type='thin_disk', name='disk')])
OBSERVATION = dict(type='pixel_spectra', name='hi')
DATASET = dict(type='pixel_spectra', data='data/ngc1313/hi.fits')
PSF = dict(type='gauss', sigma=1.5)
LSF = dict(type='gauss', sigma=15)
NOISE = dict(type='gauss', rms=0.01)
FITTER = dict(type='nautilus', n_live=2000)
PRIOR = dict(type='gauss', expr='disk_incl', mean=60, std=10)


def write(path, value):
    """Write a YAML file, and its folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    yaml.dump(value, path)


@pytest.fixture
def study(tmp_path):
    """A project with a piece of each kind, one in a folder."""
    path = tmp_path / 'study'
    study = project.create(path)
    write(path / 'galaxies/arctan.yaml', GALAXY)
    write(path / 'observations/ngc1313/hi.yaml', OBSERVATION)
    write(path / 'params/bounds.yaml', dict(properties=dict(
        disk_vsys=dict(value=0, min=-500, max=500),
        disk_incl=dict(value=45, min=0, max=90))))
    write(path / 'params/ngc1313.yaml', dict(
        properties=dict(disk_vsys=dict(value=470, min=400, max=540)),
        priors=[PRIOR]))
    write(path / 'fitters/nautilus.yaml', FITTER)
    return study


def test_a_setup_has_its_pieces_in_place(study):
    write(Path(study.path, 'datasets/ngc1313/hi.yaml'), DATASET)
    setup = dict(
        galaxies=['arctan', GALAXY], observations='ngc1313/hi',
        datasets='ngc1313/hi',
        params=['bounds', 'ngc1313', dict(properties=dict(disk_incl=60))],
        fitter='nautilus', driver=dict(type='host'))
    filename = os.path.join(study.path, 'setups/ngc1313/arctan.yaml')
    config, sources = project.resolve(setup, filename, study)
    assert config == dict(
        galaxies=[GALAXY, GALAXY], observations=[OBSERVATION],
        datasets=[DATASET],
        params=dict(
            properties=dict(
                disk_vsys=dict(value=470, min=400, max=540), disk_incl=60),
            priors=[PRIOR]),
        fitter=FITTER, driver=dict(type='host'))
    assert sources == project.Sources(
        file='setups/ngc1313/arctan.yaml',
        galaxies=['galaxies/arctan.yaml', 'setups/ngc1313/arctan.yaml'],
        observations=['observations/ngc1313/hi.yaml'],
        datasets=['datasets/ngc1313/hi.yaml'],
        params=[
            'params/bounds.yaml', 'params/ngc1313.yaml',
            'setups/ngc1313/arctan.yaml'],
        parameters=dict(
            disk_vsys='params/ngc1313.yaml',
            disk_incl='setups/ngc1313/arctan.yaml'),
        fitter='fitters/nautilus.yaml')
    assert study.setup_name(filename) == os.path.join('ngc1313', 'arctan')
    assert study.setup_name(os.path.join(study.path, 'fit.yaml')) is None


def test_observations_name_their_parts(study):
    # Their noise, PSF and LSF; the noise of mock data was in the
    # section mock, one for all or by observation name; the datasets of
    # a setup, one for each observation (null for one without data),
    # name pieces too
    path = Path(study.path)
    write(path / 'datasets/ngc1313/hi.yaml', DATASET)
    write(path / 'psfs/beam.yaml', PSF)
    write(path / 'noise/radio.yaml', NOISE)
    write(path / 'observations/named.yaml', dict(
        noise='radio', instrument=dict(psf='beam', lsf=LSF)))
    in_place = dict(type='gauss', rms=0.5)
    setup = dict(
        observations=[
            'named', 'ngc1313/hi', dict(OBSERVATION, noise=in_place)],
        datasets=['ngc1313/hi', None, DATASET],
        mock=dict(seed=1))
    filename = os.path.join(study.path, 'setups/mock.yaml')
    config, sources = project.resolve(setup, filename, study)
    assert config == dict(
        observations=[
            dict(noise=NOISE, instrument=dict(psf=PSF, lsf=LSF)),
            OBSERVATION, dict(OBSERVATION, noise=in_place)],
        datasets=[DATASET, None, DATASET],
        mock=dict(seed=1))
    # The parts in place are from the files of their observations, and
    # the datasets in place from the setup
    assert sources.datasets == [
        'datasets/ngc1313/hi.yaml', None, 'setups/mock.yaml']
    assert sources.noise == ['noise/radio.yaml', None, 'setups/mock.yaml']
    assert sources.psf == ['psfs/beam.yaml', None, None]
    assert sources.lsf == ['observations/named.yaml', None, None]


def test_a_layer_replaces_all_the_properties_of_a_parameter():
    params, owners = merge_layers([
        dict(properties={'vt': dict(value=100), 'vt[0]': 0, 'incl': 45},
             priors=[PRIOR], derived=dict(vmax='max(vt)')),
        dict(properties={'vt[1:]': dict(value=150)}, priors=[PRIOR],
             derived=dict(v22='vt[2]'), transforms=dict(file='t.py'))])
    assert params == dict(
        properties={'incl': 45, 'vt[1:]': dict(value=150)},
        priors=[PRIOR, PRIOR], derived=dict(vmax='max(vt)', v22='vt[2]'),
        transforms=dict(file='t.py'))
    assert owners == dict(vt=1, incl=0)


@pytest.mark.parametrize('setup, message', [
    (dict(galaxies=['spiral']), "galaxies[0]: the project has no piece "
                                "'spiral' of galaxies (galaxies/spiral.yaml "
                                "or .json)"),
    (dict(fitter='../galaxies/arctan'), "must be a path in fitters/"),
    (dict(observations=[dict(instrument=dict(psf='beam'))]),
     "observations[0].instrument.psf: the project has no piece 'beam' of "
     "psfs (psfs/beam.yaml or .json)"),
    (dict(params=['bounds', [3]]), "params[1]: a layer of parameters must "
                                   "be a dictionary")])
def test_invalid_names_and_layers(study, setup, message):
    filename = os.path.join(study.path, 'setups/fit.yaml')
    with pytest.raises((ConfigError, ValueError)) as e:
        project.resolve(setup, filename, study)
    assert message in str(e.value)


@pytest.mark.parametrize('setup, path', [
    (dict(galaxies=[dict(name='a', use='spiral')]), 'galaxies[0]'),
    (dict(galaxies=[GALAXY | dict(name='g')],
          params=[dict(of='g', use='spiral')]),
     'params[0]')])
def test_a_missing_piece_used_under_a_name_is_at_its_item(study, setup, path):
    with pytest.raises(ConfigError) as e:
        project.resolve(
            setup, os.path.join(study.path, 'setups/fit.yaml'), study)
    assert str(e.value).startswith(f"{path}: the project has no piece")


def test_a_new_lens_is_used_under_any_name(study):
    # It has the name of the template (a lens needs one)
    study.create_piece('lenses', 'macro')
    config, _ = project.resolve(
        dict(lenses=[dict(name='macro', use='macro')]),
        os.path.join(study.path, 'setups/fit.yaml'), study)
    assert config['lenses'] == [
        study.piece('lenses', 'macro') | dict(name='macro')]


def test_pieces_need_a_project(tmp_path):
    with pytest.raises(ConfigError, match="not in one"):
        project.resolve(
            dict(galaxies=['arctan']), str(tmp_path / 'fit.yaml'), None)
    # In place, and in layers, they do not; one item in place is a list
    # of it, as one named
    config, _ = project.resolve(
        dict(galaxies=GALAXY, params=[dict(properties=dict(a=1))]),
        str(tmp_path / 'fit.yaml'), None)
    assert config == dict(
        galaxies=[GALAXY], params=dict(properties=dict(a=1)))


def test_a_project_is_found_above_its_files(study, tmp_path):
    found = project.find(os.path.join(study.path, 'setups/ngc1313/a.yaml'))
    assert found.path == study.path
    assert project.find(tmp_path) is None
    write(tmp_path / 'newer' / project.MARKER, dict(
        format=project.FORMAT, version=FORMAT_VERSION + 1))
    with pytest.raises(ValueError, match="newer"):
        project.find(tmp_path / 'newer' / 'setups')


def test_the_runs_of_a_setup_are_numbered(study):
    # The next is one more than the greatest, made at once; folders of
    # other names, e.g. of the setups of a folder of setups, are not
    # runs of it
    runs = Path(study.runs_path('disk'))
    assert study.make_run_directory('disk') == str(runs / '1')
    assert (runs / '1').is_dir()
    for name in ('2', '7', 'warp'):
        (runs / name).mkdir(parents=True)
    assert study.make_run_directory('disk') == str(runs / '8')
    assert study.make_run_directory('disk') == str(runs / '9')
    assert study.make_run_directory('disk/warp') == str(runs / 'warp' / '1')
    with pytest.raises(ValueError, match="must be a path in runs/"):
        study.make_run_directory('../disk')


def test_the_runs_of_setups_are_listed(study):
    # By setup and number, of a folder of setups too; a run is not
    # searched for runs
    for name in ('disk', 'disk', 'disk/warp', 'arctan'):
        study.make_run_directory(name)
    Path(study.runs_path('disk'), '1', '3').mkdir()
    runs = study.runs()
    assert [(run.setup, run.number) for run in runs] == [
        ('arctan', 1), ('disk', 1), ('disk', 2), ('disk/warp', 1)]
    assert runs[1].path == os.path.join(study.runs_path('disk'), '1')
    assert study.runs('disk') == runs[1:3]
    assert study.runs('ring') == []


def test_sources_are_read_from_their_dictionary(study):
    # Of the product of a run too, whose project is left out
    sources = project.Sources(
        file='setups/fit.yaml', galaxies=['galaxies/arctan.yaml'],
        datasets=[None, 'datasets/hi.yaml'])
    product = dict(project='../../..') | sources.to_dict()
    assert project.Sources.from_dict(product) == sources
    with pytest.raises(ValueError, match="'file'"):
        project.Sources.from_dict(dict(galaxies=[]))


def test_runs_started_together_get_their_own_folders(study):
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        runs = list(pool.map(
            lambda _: study.make_run_directory('disk'), range(16)))
    assert sorted(int(Path(run).name) for run in runs) == list(range(1, 17))


def test_pieces_are_made_from_templates_in_their_folders(study):
    path = study.create_piece('observations', 'ngc1313/halpha')
    assert path == os.path.join(study.path, 'observations/ngc1313/halpha.yaml')
    with pytest.raises(FileExistsError):
        study.create_piece('observations', 'ngc1313/halpha')
    path = study.create_piece('psfs', 'beam', PSF)
    assert yaml.load(Path(path)) == PSF
    with pytest.raises(ValueError, match="pieces are in the folders"):
        study.create_piece('runs', 'x')
    with pytest.raises(ValueError, match="must be a path in setups/"):
        study.create_piece('setups', '../x')


def test_pieces_are_renamed_with_the_names_of_them(study):
    path = Path(study.path)
    (path / 'datasets').mkdir(exist_ok=True)
    write(path / 'datasets/ngc1313/hi.yaml', DATASET)
    write(path / 'psfs/beam.yaml', PSF)
    (path / 'observations/ngc1313/hi.yaml').write_text(
        "# The HI of NGC 1313\n"
        "name: hi\n"
        "# its instrument\n"
        "instrument: {psf: beam, lsf: {type: gauss, sigma: 15}}\n")
    (path / 'setups').mkdir(exist_ok=True)
    (path / 'setups/fit.yaml').write_text(
        "galaxies: [arctan]\n"
        "observations:\n"
        "- ngc1313/hi\n"
        "- {name: b, noise: radio, instrument: {psf: beam}}\n"
        "- {noise: {type: gauss, rms: 1}}\n"
        "# the data of each\n"
        "datasets: [ngc1313/hi, ngc1313/hi, null]\n"
        "params: [bounds, ngc1313]\n"
        "fitter: nautilus\n")
    assert study.references('datasets', 'ngc1313/hi') == [('setups', 'fit')]
    assert study.references('psfs', 'beam') == [
        ('observations', 'ngc1313/hi'), ('setups', 'fit')]
    assert study.references('galaxies', 'arctan') == [('setups', 'fit')]
    assert study.references('datasets', 'other') == []
    # All of them at once, each once: the setup names the dataset
    # twice
    assert study.links() == [
        (('observations', 'ngc1313/hi'), ('psfs', 'beam')),
        (('setups', 'fit'), ('galaxies', 'arctan')),
        (('setups', 'fit'), ('observations', 'ngc1313/hi')),
        (('setups', 'fit'), ('datasets', 'ngc1313/hi')),
        (('setups', 'fit'), ('params', 'bounds')),
        (('setups', 'fit'), ('params', 'ngc1313')),
        (('setups', 'fit'), ('fitters', 'nautilus')),
        (('setups', 'fit'), ('noise', 'radio')),
        (('setups', 'fit'), ('psfs', 'beam'))]
    # Renamed, the names of it follow; comments and layout stay
    target = study.rename_piece('datasets', 'ngc1313/hi', 'hi')
    assert target == str(path / 'datasets/hi.yaml')
    assert not (path / 'datasets/ngc1313').exists()
    assert (path / 'setups/fit.yaml').read_text().endswith(
        "# the data of each\n"
        "datasets: [hi, hi, null]\n"
        "params: [bounds, ngc1313]\n"
        "fitter: nautilus\n")
    study.rename_piece('observations', 'ngc1313/hi', 'hi')
    assert yaml.load(path / 'setups/fit.yaml')['observations'][0] == 'hi'
    # And of the noises of observations, where they are names
    write(path / 'noise/radio.yaml', NOISE)
    study.rename_piece('noise', 'radio', 'beam_noise')
    assert yaml.load(path / 'setups/fit.yaml')['observations'][1:] == [
        dict(name='b', noise='beam_noise', instrument=dict(psf='beam')),
        dict(noise=dict(type='gauss', rms=1))]
    with pytest.raises(FileExistsError):
        study.rename_piece('galaxies', 'arctan', 'arctan')
    with pytest.raises(FileNotFoundError):
        study.rename_piece('galaxies', 'nothing', 'other')
    with pytest.raises(ValueError, match="must be a path in galaxies/"):
        study.rename_piece('galaxies', 'arctan', '../arctan')
    # Deleted, the names of it stay
    study.delete_piece('psfs', 'beam')
    assert not (path / 'psfs/beam.yaml').exists()
    assert study.references('psfs', 'beam') == [
        ('observations', 'hi'), ('setups', 'fit')]
    with pytest.raises(FileNotFoundError):
        study.delete_piece('psfs', 'beam')
    with pytest.raises(ValueError, match="pieces are in the folders"):
        study.delete_piece('runs', 'x')


def test_pieces_are_updated_in_place(study):
    path = study.create_piece('psfs', 'beam')
    # The comment of the template says what it is, whatever its values:
    # it stays, as do the options that do not change
    study.update_piece('psfs', 'beam', dict(type='gauss', sigma=2.0))
    assert Path(path).read_text(encoding='utf-8').startswith('# A PSF')
    assert Path(path).read_text(encoding='utf-8').endswith(
        'type: gauss\nsigma: 2.0\n')
    Path(path).write_text(
        '# my seeing\ntype: gauss  # round\nsigma: 2.0\n', encoding='utf-8')
    content = dict(type='gauss', sigma=1.0)
    study.update_piece('psfs', 'beam', content)
    assert yaml.load(Path(path)) == content
    assert Path(path).read_text(encoding='utf-8').startswith('# my seeing')
    assert '# round' in Path(path).read_text(encoding='utf-8')
    with pytest.raises(FileNotFoundError):
        study.update_piece('psfs', 'nothing', content)


def test_pieces_can_be_json(study):
    # Named alike, read and written in their own format: a rename
    # rewrites the JSON setup that names it as JSON
    path = Path(study.path)
    (path / 'psfs/wide.json').parent.mkdir(parents=True, exist_ok=True)
    (path / 'psfs/wide.json').write_text(json.dumps(PSF))
    setup = path / 'setups/fit.json'
    setup.write_text(json.dumps(dict(
        observations=[dict(OBSERVATION, instrument=dict(psf='wide'))])))
    assert study.names('psfs') == ['wide']
    assert study.names('setups') == ['fit']
    assert study.piece('psfs', 'wide') == PSF
    config, sources = project.resolve(
        json.loads(setup.read_text()), str(setup), study)
    assert config['observations'][0]['instrument']['psf'] == PSF
    assert sources.psf == ['psfs/wide.json']
    target = study.rename_piece('psfs', 'wide', 'beam')
    assert target == str(path / 'psfs/beam.json')
    assert json.loads(setup.read_text())['observations'][0][
        'instrument']['psf'] == 'beam'
    study.update_piece('psfs', 'beam', dict(PSF, sigma=2.0))
    assert json.loads(Path(target).read_text(encoding='utf-8')) == dict(
        PSF, sigma=2.0)
    # One from a template has its content, without the comments
    made = study.create_piece('noise', 'mock', format='json')
    assert made.endswith('.json')
    assert json.loads(Path(made).read_text(encoding='utf-8')) == yaml.load(
        project.TEMPLATES['noise'])
    # A YAML and a JSON file of one name are an error
    write(path / 'psfs/beam.yaml', PSF)
    assert study.names('psfs') == ['beam']
    with pytest.raises(ValueError, match="a YAML and a JSON file"):
        study.piece('psfs', 'beam')
    with pytest.raises(ConfigError, match="a YAML and a JSON file"):
        project.resolve(
            dict(observations=[dict(instrument=dict(psf='beam'))]),
            str(setup), study)
    with pytest.raises(FileExistsError):
        study.create_piece('psfs', 'beam', PSF)


def test_a_json_piece_must_be_json(study):
    path = Path(study.path, 'psfs/yaml.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('type: gauss\nsigma: 1.5\n', encoding='utf-8')
    with pytest.raises(ConfigError, match="is not JSON"):
        study.piece('psfs', 'yaml')


def test_an_invalid_marker_is_reported(tmp_path):
    with pytest.raises(ValueError, match="is not a project"):
        project.open(str(tmp_path))
    marker = tmp_path / project.MARKER
    marker.write_text("format: gbkfit-project\nversion: [30\n")
    with pytest.raises(ValueError, match="is not YAML"):
        project.find(str(tmp_path / 'setups/fit.yaml'))
    marker.write_text("format: other\nversion: 30\n")
    with pytest.raises(ValueError, match="is not a marker of gbkfit-project"):
        project.open(str(tmp_path))
    marker.write_text(f"format: gbkfit-project\nversion: {FORMAT_VERSION + 1}\n")
    with pytest.raises(ValueError, match="newer than"):
        project.open(str(tmp_path))


def test_the_folders_of_the_sections_that_name_pieces():
    assert project.piece_folder('lsf') == 'lsfs'
    assert set(project.piece_sections()) >= {'galaxies', 'fitter', 'psf'}
    with pytest.raises(ValueError, match="name pieces are"):
        project.piece_folder('lsfx')


def test_the_families_of_the_pieces_of_folders():
    # (known once the modules of setups are imported)
    import gbkfit.setup  # noqa: F401
    families = {project.piece_family(folder) for folder in project.FOLDERS}
    assert families - {None} <= set(registered_families())
    assert project.piece_family('psfs') == 'psf'
    assert project.piece_family('galaxies') is None
    with pytest.raises(ValueError, match="folders of pieces and setups"):
        project.piece_family('data')


def test_links_name_their_pieces(study):
    write(Path(study.path, 'setups/fit.yaml'), dict(galaxies=['arctan']))
    [link] = study.links()
    assert link.source == project.PieceRef('setups', 'fit')
    assert (link.target.folder, link.target.name) == ('galaxies', 'arctan')


def test_setups_use_pieces_at_their_paths_once_resolved(study):
    # By name, under a name of the setup, as a layer of params, and
    # through an observation that names them
    write(Path(study.path, 'observations/ngc1313/hi.yaml'),
          OBSERVATION | dict(instrument=dict(psf='beam')))
    write(Path(study.path, 'setups/fit.yaml'), dict(
        galaxies=['other', dict(name='twin', use='arctan')],
        observations='ngc1313/hi', params=['bounds', 'ngc1313'],
        fitter='nautilus'))
    write(Path(study.path, 'setups/mock.yaml'), dict(
        galaxies='arctan', observations=[dict(instrument=dict(psf='beam'))]))
    assert study.uses('galaxies', 'arctan') == dict(
        fit=[['galaxies', 1]], mock=[['galaxies', 0]])
    assert study.uses('params', 'ngc1313') == dict(fit=[['params']])
    assert study.uses('fitters', 'nautilus') == dict(fit=[['fitter']])
    psf = ['observations', 0, 'instrument', 'psf']
    assert study.uses('psfs', 'beam') == dict(fit=[psf], mock=[psf])
    assert study.uses('lenses', 'cluster') == {}


def test_files_are_those_of_pieces(study):
    def ref(path):
        return study.piece_ref(os.path.join(study.path, path))
    assert ref('observations/ngc1313/hi.yaml') == ('observations', 'ngc1313/hi')
    assert ref('data/ngc1313/hi.fits') is None
    assert ref(project.MARKER) is None


# Code review 2026-12 (top-level pass)


def test_a_piece_is_updated_with_numpy_values_and_never_emptied(study):
    # A value that YAML could not write left the piece empty
    path = study.create_piece('psfs', 'beam')
    study.update_piece(
        'psfs', 'beam', dict(type='gauss', sigma=np.float64(2.5)))
    assert yaml.load(Path(path)) == dict(type='gauss', sigma=2.5)
    before = Path(path).read_text(encoding='utf-8')
    with pytest.raises(ruamel.yaml.representer.RepresenterError):
        study.update_piece('psfs', 'beam', dict(type='gauss', sigma=object()))
    assert Path(path).read_text(encoding='utf-8') == before


def test_a_setup_from_its_template_names_pieces_of_any_name(study):
    # A galaxy named 1 became the number 1
    study.delete_piece('galaxies', 'arctan')
    write(Path(study.path, 'galaxies/1.yaml'), GALAXY)
    study.create_piece('setups', 'new')
    setup = study.piece('setups', 'new')
    assert setup['galaxies'] == ['1']
    assert setup['observations'] == ['ngc1313/hi']


def test_a_piece_that_is_not_text_is_a_config_error(study):
    Path(study.path, 'psfs').mkdir(exist_ok=True)
    Path(study.path, 'psfs/beam.yaml').write_bytes(b'\xff\xfe\x00')
    with pytest.raises(ConfigError, match="is not YAML"):
        study.piece('psfs', 'beam')
