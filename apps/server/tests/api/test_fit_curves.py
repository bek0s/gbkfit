"""The routes of the curves of the galaxies of runs and setups."""

import pathlib

import numpy as np
import pytest

import gbkfit.outputs
from gbkfit.config import FORMAT_VERSION

from builders import write_pair


def test_the_curves_of_each_galaxy_of_a_run_are_given(client, root):
    run = write_pair(root)

    def curves(galaxy):
        return client.post('/api/v1/views/run-curves', json=dict(
            run=run, galaxy=galaxy))
    east, west = (
        curves(galaxy).json()['curves']['rotation'] for galaxy in (0, 1))
    assert west[-1] == pytest.approx(2 * east[-1])
    assert curves(2).status_code == 422


def test_the_curves_of_a_run_have_bands_of_its_samples(client, root):
    # Of a disk rotating at 100 km/s at its best fit, of samples of 90
    # to 110 km/s: its rotation at the best fit far out, within its
    # bands; of a sampler, of a nested one, whose first samples, at 140
    # km/s, have next to no weight, and of least squares; a run without
    # samples has none
    from astropy.table import Table

    config = dict(
        version=FORMAT_VERSION, driver=dict(type='host'),
        galaxies=[dict(components=[dict(
            type='line_thin_disk', loose=False, tilted=False,
            rnodes=list(range(8)), rptraits=dict(type='exponential'),
            vptraits=dict(type='arctan', direction='tan'),
            dptraits=dict(type='uniform'))])],
        observations=[dict(
            type='pixel_spectra', size=[8, 8],
            spectral=dict(size=10, step=20, rval=-90, convention='radio'))],
        params=dict(properties=dict(
            xpos=0, ypos=0, posa=30, incl=60, rpt_a=1, rpt_s=3, vsys=0,
            vpt_rt=0.1, dpt_a=10, vpt_vt=dict(value=100, min=50, max=150))))
    speeds = np.linspace(90, 110, 21)
    samples = (
        ('posterior', dict(vpt_vt=speeds)),
        ('posterior', dict(
            vpt_vt=np.append(np.full(40, 140), speeds),
            weight=np.append(np.full(40, 1e-9), np.full(21, 1 / 21)))),
        ('laplace', dict(vpt_vt=speeds)),
        None)
    for number, sampled in enumerate(samples, 1):
        path = pathlib.Path(root, f'study/runs/disk/{number}')
        with gbkfit.outputs.create(str(path), 'fit') as writer:
            writer.write('fit/restart.yaml', 'restart_config', config)
            if sampled is not None:
                kind, table = sampled
                writer.write(f'fit/{kind}.ecsv', kind, Table(table))
    far = 100 * 2 / np.pi * np.arctan(7 / 0.1)
    for number in (1, 2, 3):
        curves = client.post('/api/v1/views/run-curves', json=dict(
            run=f'study/runs/disk/{number}')).json()
        assert curves['nsamples'] == 21
        assert curves['curves']['radius'][-1] == 7
        assert curves['curves']['rotation'][-1] == pytest.approx(far)
        assert curves['low']['rotation'][-1] == pytest.approx(
            far * 0.9317, rel=3e-3)
        assert curves['high']['rotation'][-1] == pytest.approx(
            far * 1.0683, rel=3e-3)
    alone = client.post('/api/v1/views/run-curves', json=dict(
        run='study/runs/disk/4')).json()
    assert alone['nsamples'] == 0 and alone['low'] == {}


def test_the_curves_of_a_setup_are_at_its_starts(client, root):
    # With the scales of its mass, which have no errors; whatever its
    # fitter; none of a galaxy that it does not have
    galaxy = dict(
        components=[dict(
            type='line_thin_disk', loose=False, tilted=False,
            rnodes=list(range(8)), rptraits=dict(type='exponential'),
            vptraits=dict(type='arctan', direction='tan'),
            dptraits=dict(type='uniform'))],
        distance=dict(type='parameter'),
        mass=[dict(type='halo', name='dark', profile=dict(
            type='nfw', parameterisation='velocity_concentration'))])
    setup = dict(
        galaxies=[galaxy], observations=[dict(
            type='pixel_spectra', size=[8, 8],
            spectral=dict(size=10, step=20, rval=-90, convention='radio'))],
        fitter=dict(type='no such fitter'))

    def curves(speed, galaxy=0):
        properties = dict(
            xpos=0, ypos=0, posa=30, incl=60, rpt_a=1, rpt_s=3, vsys=0,
            vpt_rt=0.1, dpt_a=10, distance=10, mass_dark_c=10,
            mass_dark_v=100, vpt_vt=dict(value=speed, min=50, max=400))
        return client.post('/api/v1/views/setup-curves', json=dict(
            path='study/setups/new.yaml', galaxy=galaxy,
            setup=dict(setup, params=dict(properties=properties))))
    slow, fast = (curves(speed).json() for speed in (100, 200))
    assert fast['curves']['rotation'][-1] == pytest.approx(
        2 * slow['curves']['rotation'][-1])
    assert slow['nsamples'] == 0 and slow['low'] == {}
    assert slow['masses'] and all(
        scale['below'] is None for scale in slow['masses'])
    assert curves(100, galaxy=1).status_code == 422


def test_the_scales_of_the_mass_of_a_run_have_errors(client, root):
    # Of a halo of 150 km/s and a concentration of 10 at the best fit:
    # of a posterior (whose first samples have next to no weight), the
    # median, and its 16th to 84th percentiles; of refits or of Laplace
    # samples, the best fit and half of these; a sample that the halo
    # does not take is left out, and what no free parameter changes has
    # no errors
    from astropy.table import Table

    config = dict(
        version=FORMAT_VERSION, driver=dict(type='host'),
        galaxies=[dict(
            components=[dict(
                type='line_thin_disk', loose=False, tilted=False,
                rnodes=list(range(8)), rptraits=dict(type='exponential'),
                vptraits=dict(type='arctan', direction='tan'),
                dptraits=dict(type='uniform'))],
            distance=dict(type='parameter'),
            mass=[dict(type='halo', name='dark', profile=dict(
                type='nfw', parameterisation='velocity_concentration'))])],
        observations=[dict(
            type='pixel_spectra', size=[8, 8],
            spectral=dict(size=10, step=20, rval=-90, convention='radio'))],
        params=dict(properties=dict(
            xpos=0, ypos=0, posa=30, incl=60, rpt_a=1, rpt_s=3, vsys=0,
            vpt_rt=0.1, dpt_a=10, vpt_vt=100, distance=10,
            mass_dark_c=10, mass_dark_v=dict(value=150, min=50, max=250))))
    speeds = np.linspace(100, 220, 121)
    samples = dict(
        posterior=dict(
            mass_dark_v=np.append(np.full(40, 60), speeds),
            weight=np.append(np.full(40, 1e-9), np.full(121, 1 / 121))),
        bootstrap=dict(mass_dark_v=speeds),
        laplace=dict(mass_dark_v=np.append(speeds, [-20, -10])))
    given = {}
    for number, (kind, columns) in enumerate(samples.items(), 1):
        run = f'study/runs/halo/{number}'
        with gbkfit.outputs.create(str(pathlib.Path(root, run)), 'fit') as writer:
            writer.write('fit/restart.yaml', 'restart_config', config)
            writer.write(f'fit/{kind}.ecsv', kind, Table(columns))
        curves = client.post(
            '/api/v1/views/run-curves', json=dict(run=run)).json()
        masses = curves['masses']
        assert {scale['component'] for scale in masses} == {'dark'}
        given[kind] = {scale['name']: scale for scale in masses}
    speed = {kind: given[kind]['v200c_dark'] for kind in given}
    assert speed['posterior']['unit'] == 'km s-1'
    for kind, value in dict(posterior=160, bootstrap=150, laplace=150).items():
        assert speed[kind]['value'] == pytest.approx(value, abs=0.6)
        assert speed[kind]['below'] == pytest.approx(41, abs=0.6)
        assert speed[kind]['above'] == pytest.approx(41, abs=0.6)
        concentration = given[kind]['c200c_dark']
        assert concentration['value'] == pytest.approx(10)
        assert concentration['below'] is concentration['above'] is None
        assert given[kind]['m200c_dark']['above'] > 0
