"""
Tests for the runs of GBKFIT: their manifest, writer and reader
(gbkfit.outputs).
"""

import datetime
import json
import pathlib
import subprocess
import sys
import time

import astropy.io.fits as fits
import astropy.units as u
import numpy as np
import pytest
from astropy.table import Table

import gbkfit
from gbkfit import outputs
from gbkfit.grid import Coords, GridData
from gbkfit.io import (
    Beam, header_beam, read_arrays, read_data, read_header)


COORDS = Coords((2.0, 3.0), (11.5, 9.5), (150.0, 2.0), 30.0)


def test_products_are_found_by_kind_and_ids_and_read_back():
    with outputs.create('run', 'eval', options=dict(mode='model')) as run:
        run.write(
            'observations/ngc1313/model/vlos.fits', 'model',
            GridData(np.ones((20, 24)), COORDS, None, u.km / u.s),
            observation='ngc1313', item='vlos')
        run.write(
            'observations/ngc1313/model/mmap0.fits', 'model',
            np.zeros((20, 24)), unit=u.Jy / u.beam,
            observation='ngc1313', item='mmap0')
        run.write(
            'galaxies/main/components/disk/rotation.ecsv', 'rotation_curve',
            Table(dict(r=[1.0, 2.0] * u.arcsec, v=[50.0, 80.0] * u.km / u.s)),
            galaxy='main', component='disk')
        run.write('params.json', 'params', dict(vsys=1.0, bad=np.nan))
    run = outputs.open('run')
    assert (run.task, run.options, run.status) == \
        ('eval', dict(mode='model'), 'complete')
    assert len(run.products('model', observation='ngc1313')) == 2

    vlos = run.read(run.product('model', item='vlos'))
    assert vlos.header['BUNIT'] == 'km s-1'
    assert vlos.header['GBKFKIND'] == 'model'
    assert vlos.header['GBKFVER'] == gbkfit.__version__
    _, coords = read_data(
        run.filename(run.product('model', item='vlos')))
    np.testing.assert_allclose(coords.rval, COORDS.rval)
    assert run.read(run.product('model', item='mmap0')).header['BUNIT'] == \
        'Jy beam-1'

    rotation = run.read(run.product('rotation_curve', component='disk'))
    assert rotation['v'].unit == u.km / u.s
    # Strict JSON: NaN is null
    assert run.read(run.product('params')) == dict(vsys=1.0, bad=None)


def test_values_are_written_as_fits_as_a_run_writes_them(tmp_path):
    # Data on a grid with their coordinates and unit, an array in the
    # unit given, with the provenance of a product; nothing else
    filename = str(tmp_path / 'vlos.fits')
    outputs.write_fits(
        filename, GridData(np.ones((20, 24)), COORDS, None, u.km / u.s),
        cards=outputs.provenance_cards('view', 'model'))
    data, coords = read_data(filename)
    assert data.shape == (20, 24)
    np.testing.assert_allclose(coords.rval, COORDS.rval)
    header = fits.getheader(filename)
    assert (header['BUNIT'], header['GBKFTASK'], header['GBKFKIND']) == \
        ('km s-1', 'view', 'model')
    outputs.write_fits(
        filename, np.zeros((2, 3)), unit=u.Jy, overwrite=True)
    assert fits.getheader(filename)['BUNIT'] == 'Jy'
    with pytest.raises(TypeError):
        outputs.write_fits(filename, dict(a=1), overwrite=True)
    with pytest.raises(TypeError, match="unit is given only"):
        outputs.write_fits(
            filename, GridData(np.ones((2, 2)), COORDS, None, None),
            unit=u.Jy, overwrite=True)


def test_files_have_the_beam_of_their_values(tmp_path):
    # In the header, or, of a beam for each channel, as CASA has them:
    # in a table, which data without channels have no place for
    def written(data, spectral_axis, beam):
        filename = str(tmp_path / 'file.fits')
        n = data.ndim
        coords = Coords(
            (2.0, 2.0, 10.0)[:n], (3.0, 3.0, 0.0)[:n],
            (150.0, 2.0, 100.0)[:n], 0.0)
        outputs.write_fits(filename, GridData(
            data, coords, spectral_axis, u.Jy / u.beam, beam), overwrite=True)
        return filename, header_beam(read_header(filename), filename)
    one = Beam(6.0, 4.5, 30.0)
    filename, beam = written(np.ones((5, 6)), None, one)
    np.testing.assert_allclose(beam[:3], one[:3])
    assert fits.getheader(filename)['BMAJ'] == pytest.approx(6 / 3600)
    channels = Beam(*np.array([[6, 5, 4], [3, 3, 2], [10, 20, 30.0]]))
    filename, beam = written(np.ones((3, 5, 6)), 2, channels)
    np.testing.assert_allclose(beam[:3], channels[:3])
    assert read_arrays(filename).beam.bmaj.tolist() == [6, 5, 4]
    assert written(np.ones((5, 6)), None, channels)[1] is None


def test_a_product_of_the_same_path_is_replaced():
    run = outputs.create('run', 'fit')
    run.write('fit/best.json', 'best', dict(chi2=10.0))
    assert outputs.open('run').status == 'running'
    run.write('fit/best.json', 'best', dict(chi2=5.0))
    reader = outputs.open('run')
    assert reader.read(reader.product('best')) == dict(chi2=5.0)


def test_reopened_runs_keep_their_products():
    with outputs.create('run', 'fit') as run:
        run.write('fit/result.json', 'fit_result', dict(chi2=1.0))
    with outputs.reopen('run') as run:
        assert outputs.open('run').status == 'running'
        run.write('fit/bootstrap.ecsv', 'bootstrap', Table(dict(a=[1.0])))
    reader = outputs.open('run')
    assert [p.kind for p in reader.products()] == ['fit_result', 'bootstrap']
    assert reader.status == 'complete'


def test_a_run_left_by_an_error_has_failed():
    with pytest.raises(RuntimeError):
        with outputs.create('run', 'fit'):
            raise RuntimeError
    assert outputs.open('run').status == 'failed'


def test_a_run_left_by_a_request_to_stop_is_interrupted():
    with pytest.raises(KeyboardInterrupt):
        with outputs.create('run', 'fit'):
            raise KeyboardInterrupt
    assert outputs.open('run').status == 'interrupted'


def test_an_open_run_rewrites_its_manifest(monkeypatch):
    times = iter(f'2026-01-01T00:00:{i:02d}+00:00' for i in range(60))
    monkeypatch.setattr(outputs, '_now', lambda: next(times))
    monkeypatch.setattr(outputs, '_HEARTBEAT', 0.01)
    run = outputs.create('run', 'fit')
    first = outputs.open('run').updated
    deadline = time.monotonic() + 10
    while outputs.open('run').updated == first:
        assert time.monotonic() < deadline, "the manifest was not rewritten"
        time.sleep(0.01)
    run.close()
    assert not run._heartbeat.is_alive()


def test_a_run_whose_manifest_is_stale_is_interrupted():
    with outputs.create('run', 'fit'):
        pass
    manifest = json.loads(
        pathlib.Path('run', outputs.MANIFEST).read_text(encoding='utf-8'))
    for status, age, state in [
            ('running', 0, 'running'), ('running', 3600, 'interrupted'),
            ('complete', 3600, 'complete'), ('failed', 3600, 'failed')]:
        updated = datetime.datetime.now(datetime.UTC) \
            - datetime.timedelta(seconds=age)
        info = manifest | dict(status=status, updated=updated.isoformat())
        assert outputs.Run('run', info).state == state


def test_a_run_whose_process_died_is_interrupted_at_once():
    # Killed, as by the system for want of memory: it says nothing
    script = (
        "import os, signal; from gbkfit import outputs; "
        "run = outputs.create('run', 'fit'); print(flush=True); "
        "input(); os.kill(os.getpid(), signal.SIGKILL)")
    with subprocess.Popen(
            [sys.executable, '-c', script], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE) as process:
        process.stdout.readline()
        assert outputs.open('run').state == 'running'
        process.communicate(b'\n')
    run = outputs.open('run')
    assert (run.status, run.state) == ('running', 'interrupted')
    outputs.reopen('run').close()
    # Of another machine, it is not known, nor of an older manifest
    path = pathlib.Path('run', outputs.MANIFEST)
    manifest = json.loads(path.read_text(encoding='utf-8'))
    manifest['status'] = 'running'
    manifest['process']['machine'] = 'elsewhere'
    assert outputs.Run('run', manifest).state == 'running'
    del manifest['process']
    assert outputs.Run('run', manifest).state == 'running'


def test_files_of_other_code_are_recorded():
    run = outputs.create('run', 'fit')
    with open(run.filename('logs/gbkfit.log'), 'w', encoding='utf-8') as f:
        f.write('fitting\n')
    run.record('logs/gbkfit.log', 'log', 'log')
    reader = outputs.open('run')
    product = reader.product('log')
    with open(reader.filename(product), encoding='utf-8') as f:
        assert f.read() == 'fitting\n'
    with pytest.raises(ValueError, match='no reader'):
        reader.read(product)


@pytest.mark.parametrize('path', [
    '../out.json', '/tmp/out.json', 'gbkfit.json', 'out.txt'])
def test_invalid_paths_are_refused(path):
    run = outputs.create('run', 'eval')
    with pytest.raises(ValueError):
        run.write(path, 'params', {})


def test_values_must_suit_the_format():
    run = outputs.create('run', 'eval')
    with pytest.raises(TypeError, match='cannot be written'):
        run.write('out.fits', 'params', dict(a=1))
    with pytest.raises(TypeError, match='cannot be written'):
        run.write('out.json', 'model', np.zeros(3))
    with pytest.raises(TypeError, match='carries its own'):
        run.write(
            'out.fits', 'model',
            GridData(np.ones((20, 24)), COORDS, None), unit=u.K)


def test_lookups_of_one_product_need_exactly_one():
    run = outputs.create('run', 'eval')
    run.write('a.json', 'params', {}, observation='a')
    run.write('b.json', 'params', {}, observation='b')
    reader = outputs.open('run')
    with pytest.raises(LookupError, match='has 2 products'):
        reader.product('params')
    with pytest.raises(LookupError, match='has 0 products'):
        reader.product('model')


def test_existing_directories():
    outputs.create('run', 'eval')
    with pytest.raises(FileExistsError):
        outputs.create('run', 'eval')
    assert outputs.create('run', 'eval', 'unique').path.endswith('run_1')
    assert outputs.create('run', 'eval', 'overwrite').path.endswith('run')


def test_only_runs_of_known_versions_are_opened(tmp_path):
    with pytest.raises(ValueError, match='not a run'):
        outputs.open(str(tmp_path))
    outputs.create('run', 'eval')
    manifest = json.load(open('run/gbkfit.json', encoding='utf-8'))
    manifest['version'] = outputs.FORMAT_VERSION + 1
    json.dump(manifest, open('run/gbkfit.json', 'w', encoding='utf-8'))
    with pytest.raises(ValueError, match='upgrade GBKFIT'):
        outputs.open('run')


def test_make_directory(tmp_path):
    path = tmp_path / 'out'
    assert outputs.make_directory(str(path), 'fail') == str(path)
    assert path.is_dir()
    with pytest.raises(FileExistsError, match="already exists"):
        outputs.make_directory(str(path), 'fail')
    assert outputs.make_directory(str(path), 'overwrite') == str(path)
    # Each unique directory is new
    first = outputs.make_directory(str(path), 'unique')
    second = outputs.make_directory(str(path), 'unique')
    assert first == str(tmp_path / 'out_1')
    assert second == str(tmp_path / 'out_2')
    (tmp_path / 'file').write_text('')
    with pytest.raises(FileExistsError, match="exists as a file"):
        outputs.make_directory(str(tmp_path / 'file'), 'overwrite')


def test_make_directory_refuses_unknown_choices(tmp_path):
    # A mistyped if_exists made a new numbered directory, as 'unique'
    with pytest.raises(ValueError, match="if_exists"):
        outputs.make_directory(str(tmp_path / 'out'), 'overwite')
    assert not (tmp_path / 'out').exists()


# Code review 2026-12 (top-level pass)


def test_a_running_run_is_not_reopened():
    # A second writer dropped the products of the first from the
    # manifest
    with outputs.create('run', 'fit'):
        with pytest.raises(ValueError, match="still running"):
            outputs.reopen('run')
    outputs.reopen('run').close()


def test_a_product_of_ids_that_are_not_strings_is_not_written():
    # Its file was written, and left out of the manifest
    with outputs.create('run', 'eval') as run:
        with pytest.raises(TypeError, match="ids are strings"):
            run.write('a.json', 'value', 1, item=1)
        assert not pathlib.Path('run/a.json').exists()


def test_a_run_is_interrupted_from_another_process():
    script = (
        "import time; from gbkfit import outputs\n"
        "with outputs.create('run', 'fit'):\n"
        "    print(flush=True); time.sleep(60)")
    with subprocess.Popen(
            [sys.executable, '-c', script], stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL) as process:
        process.stdout.readline()
        outputs.open('run').interrupt()
        process.wait(10)
    run = outputs.open('run')
    assert run.status == 'interrupted'
    with pytest.raises(RuntimeError, match='run is not running$'):
        run.interrupt()


def test_a_run_of_another_machine_is_not_interrupted():
    with outputs.create('run', 'fit'):
        manifest = json.loads(
            pathlib.Path('run', outputs.MANIFEST).read_text(encoding='utf-8'))
        process = dict(machine='elsewhere', id=manifest['process']['id'])
        for other in (process, None):
            with pytest.raises(RuntimeError, match='on this machine'):
                outputs.Run('run', manifest | dict(process=other)).interrupt()


def test_a_run_stopped_by_its_control_is_interrupted():
    # It read 'failed'
    from gbkfit.control import Stopped
    with pytest.raises(Stopped):
        with outputs.create('run', 'fit'):
            raise Stopped("asked to stop")
    assert outputs.open('run').state == 'interrupted'
