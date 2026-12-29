"""The route of the views of files of data and of datasets."""

import pathlib

import numpy as np
import pytest
from astropy.io import fits

from answers import read_arrays, viewed
from builders import SKY_REFERENCES, age, write_cube


# Channels of 10 km/s, from 0
CHANNELS = dict(
    CTYPE3='VRAD', CRVAL3=0, CDELT3=10000, CRPIX3=1, CUNIT3='m/s')

WHOLE = dict(kind='field')


def file(path, **reading):
    """A file of the project to look at, read so."""
    return dict(kind='data-file', file=f'study/{path}', reading=reading)


def dataset(**options):
    """A dataset of a cube of the project to look at."""
    return dict(
        kind='dataset', project='study',
        dataset=dict(type='pixel_spectra') | options)


def moments(*maps, **options):
    """A view of moment maps."""
    return dict(
        view='moments', maps=maps or ['moment0', 'moment1'], **options)


def test_the_views_of_a_call_are_answered_in_their_order(client, root):
    # A line of flux 1 at 20 km/s, in a cube with an axis of Stokes
    values = np.zeros((1, 5, 3, 4), np.float32)
    values[0, 2] = 1
    pathlib.Path(root, 'study/data').mkdir(exist_ok=True)
    fits.writeto(pathlib.Path(root, 'study/data/cube.fits'), values, fits.Header(
        dict(CTYPE1='RA---TAN', CRVAL1=10, CDELT1=-1 / 3600, CUNIT1='deg',
             CTYPE2='DEC--TAN', CRVAL2=-30, CDELT2=1 / 3600, CUNIT2='deg',
             BUNIT='Jy/beam')
        | CHANNELS | dict(CTYPE4='STOKES', CRVAL4=1, CDELT4=1, CRPIX4=1)))
    of = file('data/cube.fits')
    (plane, pixel, refused, whole, maps, cut), arrays = viewed(
        client, of, dict(view='planes', channel=2),
        dict(view='spectra', region=dict(kind='pixel', x=1, y=2)),
        dict(view='planes', channel=5), dict(view='spectra', region=WHOLE),
        moments(seed_snr=0), dict(view='pv', position_angle=0))
    assert plane['nchannels'] == 5
    assert plane['position'] == dict(value=20, unit='km s-1')
    assert plane['planes'] == [dict(
        kind='data', array='0/data', unit='Jy beam-1',
        display_range=[0, 1], data_range=[0, 1])]
    np.testing.assert_array_equal(arrays['0/data'], np.ones((3, 4)))
    assert pixel['spectra'][0]['values'] == [0, 0, 1, 0, 0]
    assert pixel['spectral_axis'] == dict(
        quantity='velocity', unit='km s-1',
        values=pytest.approx([0, 10, 20, 30, 40]))
    assert refused == dict(
        view='refused', problem="no channel 5, only 0 to 4")
    assert (whole['reduction'], whole['npixels']) == ('sum', 12)
    assert whole['spectra'][0]['values'] == [0, 0, 12, 0, 0]
    assert [x['array'] for x in maps['maps']] == [
        '4/data/moment0', '4/data/moment1']
    assert [x['unit'] for x in maps['maps']] == [
        'Jy km beam-1 s-1', 'km s-1']
    np.testing.assert_allclose(arrays['4/data/moment0'], 10)
    np.testing.assert_allclose(arrays['4/data/moment1'], 20)
    assert arrays[cut['diagrams'][0]['array']].shape == (
        5, len(cut['positions']))
    assert cut['pixel_scale'] == pytest.approx(1)


def test_the_series_of_h3_and_h4_is_fitted_if_asked_for(client, root):
    values = np.zeros((9, 3, 3))
    values[:, 1, 1] = np.exp(-0.5 * ((np.arange(9) - 4) / 1.5) ** 2)
    path = write_cube(root, 'cube.fits', values, **CHANNELS)
    [view], arrays = viewed(
        client, file(path), moments('h3', 'moment1', 'h4', seed_snr=0))
    assert [x['name'] for x in view['maps']] == ['h3', 'moment1', 'h4']
    assert arrays['0/data/moment1'][1, 1] == pytest.approx(40)
    assert arrays['0/data/h3'][1, 1] == pytest.approx(0, abs=1e-3)


@pytest.mark.parametrize('kind, error', [
    ('sigma', 12 ** 0.5), ('variance', 12), ('inverse_variance', 1 / 12)])
def test_the_sum_of_a_file_of_errors_is_the_error_of_the_sum(
        client, root, kind, error):
    values = np.zeros((2, 3, 4))
    values[1] = 1
    path = write_cube(root, 'error.fits', values, **CHANNELS)
    [view], _ = viewed(
        client, file(path) | dict(error_kind=kind),
        dict(view='spectra', region=WHOLE))
    assert view['spectra'][0]['values'] == [None, pytest.approx(error)]


def test_every_view_of_a_file_reads_its_spectral_axis_as_given(
        client, root):
    # A line in the second channel of a cube of frequencies that rise:
    # seen in GHz as they are; of a rest, in velocities, its channels
    # turned to increase, in every view alike
    rest = 1420.405752e6
    values = np.zeros((5, 3, 4))
    values[1] = 1
    path = write_cube(
        root, 'hi.fits', values, CTYPE3='FREQ', CRVAL3=rest, CRPIX3=3,
        CDELT3=1e5, CUNIT3='Hz')
    views = (
        dict(view='spectra', region=WHOLE),
        dict(view='planes', channel=3), moments(seed_snr=0))
    (spectra, plane, refused), _ = viewed(client, file(path), *views)
    assert spectra['spectral_axis']['quantity'] == 'frequency'
    assert spectra['spectral_axis']['unit'] == 'GHz'
    assert spectra['spectra'][0]['values'] == [0, 12, 0, 0, 0]
    assert 'rest of a line' in refused['problem']
    (spectra, plane, _), arrays = viewed(client, file(
        path, spectral=dict(rest='1420.405752 MHz')), *views)
    width = 299792.458 * 1e5 / rest
    assert spectra['spectral_axis'] == dict(
        quantity='velocity', unit='km s-1',
        values=pytest.approx(width * np.arange(-2, 3)))
    assert spectra['spectra'][0]['values'] == [0, 0, 0, 12, 0]
    assert plane['position']['value'] == pytest.approx(width)
    assert np.all(arrays['1/data'] == 1)
    np.testing.assert_allclose(arrays['2/data/moment1'], width)


@pytest.mark.parametrize('cards, reading, expected', [
    # Logarithmic wavelengths: with a rest, velocities
    (dict(CTYPE3='WAVE-LOG', CRVAL3=6564.61e-10, CRPIX3=3,
          CDELT3=1.5e-10, CUNIT3='m'), {}, ('wavelength', 'um', None)),
    (dict(CTYPE3='WAVE-LOG', CRVAL3=6564.61e-10, CRPIX3=3,
          CDELT3=1.5e-10, CUNIT3='m'), dict(rest='6564.61 Angstrom'),
     ('velocity', 'km s-1', 299792.458 * 1.5 / 6564.61)),
    # Velocities without a unit: in m/s, as FITS reads them, or in the
    # one given
    (dict(CTYPE3='VRAD', CRVAL3=0, CRPIX3=1, CDELT3=10), {},
     ('velocity', 'km s-1', 0.01)),
    (dict(CTYPE3='VRAD', CRVAL3=0, CRPIX3=1, CDELT3=10), dict(unit='km/s'),
     ('velocity', 'km s-1', 10)),
    # Without a type, as given
    (dict(CRVAL3=0, CRPIX3=1, CDELT3=10),
     dict(kind='radio_velocity', unit='km/s'), ('velocity', 'km s-1', 10))])
def test_the_spectral_axis_of_a_file_is_what_its_header_or_reading_says(
        client, root, cards, reading, expected):
    path = write_cube(root, 'cube.fits', np.ones((5, 3, 4)), **cards)
    [view], _ = viewed(
        client, file(path, spectral=reading),
        dict(view='spectra', region=WHOLE))
    axis = view['spectral_axis']
    quantity, unit, width = expected
    assert (axis['quantity'], axis['unit']) == (quantity, unit)
    if width is not None:
        np.testing.assert_allclose(np.diff(axis['values']), width, rtol=1e-6)


def test_a_file_without_a_spectral_type_is_seen_in_channels(client, root):
    path = write_cube(
        root, 'cube.fits', np.ones((5, 3, 4)), CRVAL3=0, CRPIX3=1, CDELT3=10)
    [spectra, plane], _ = viewed(
        client, file(path), dict(view='spectra', region=WHOLE),
        dict(view='planes', channel=1))
    assert spectra['spectral_axis'] is None and plane['position'] is None


def test_a_file_that_cannot_be_read_so_is_refused(client, root):
    path = write_cube(
        root, 'cube.fits', np.ones((5, 3, 4)), CTYPE3='VRAD', CRVAL3=0,
        CRPIX3=1, CDELT3=10)

    def refused(of):
        response = client.post('/api/v1/views', json=dict(
            of=of, views=[dict(view='planes')]))
        return response.status_code, response.json()['detail']
    assert refused(file(path, spectral=dict(unit='Angstrom'))) == (
        422, "CUNIT3 'Angstrom' not of VRAD")
    assert refused(file(path) | dict(array=3)) == (422, 'it has no HDU 3')
    assert refused(file('data/none.fits'))[0] == 404


def test_a_map_is_viewed_as_a_cube_of_one_channel(client, root):
    # A moment map, with an axis of length 1, as other codes write
    # them
    values = np.arange(12).reshape(1, 3, 4)
    path = write_cube(
        root, 'map.fits', values, CTYPE3='VRAD', CDELT3=1000, CUNIT3='m/s')
    [view], arrays = viewed(client, file(path), dict(view='planes'))
    np.testing.assert_array_equal(arrays['0/data'], values[0])
    assert (view['nchannels'], view['position']) == (1, None)
    assert view['planes'][0]['data_range'] == [0, 11]


def test_a_file_that_changes_is_read_again(client, root):
    path = write_cube(root, 'cube.fits', np.ones((5, 3, 4)), **CHANNELS)
    # One that is read as it is written can be half of it
    age(pathlib.Path(root, 'study', path))
    asked = dict(
        of=file(path), views=[dict(view='spectra', region=WHOLE)])

    def seen():
        header, _ = read_arrays(client.post('/api/v1/views', json=asked))
        spectrum = header['views'][0]['spectra'][0]
        return header['revision'], spectrum['values'][0]
    revision, value = seen()
    assert value == 12 and seen() == (revision, value)
    fits.writeto(
        pathlib.Path(root, 'study/data/cube.fits'),
        np.full((5, 3, 4), 2, np.float32), overwrite=True)
    other, value = seen()
    assert value == 24 and other != revision


def test_the_moments_of_a_dataset_are_of_its_mask_errors_and_channels(
        client, root):
    # Noise of 1; an artefact of 30 at 10 km/s in a block of pixels; and
    # a galaxy of 2, too faint for seeds of 5, in another, that turns
    # about 50 km/s: from 30 to 70 km/s
    values = np.random.default_rng(1).normal(0, 1, (11, 12, 12))
    artefact, galaxy = np.zeros((2, 12, 12), bool)
    artefact[1:4, 1:4] = galaxy[6:11, 6:11] = True
    values[0:3, artefact] += 30
    mask = np.zeros(values.shape)
    for x in range(6, 11):
        mask[x - 4:x - 1, 6:11, x] = 1
    values += 2 * mask
    cube, light, cut = (
        write_cube(root, name, array, **CHANNELS) for name, array in (
            ('cube.fits', values), ('mask.fits', mask),
            ('cut.fits', np.where(values > 10, values, np.nan))))

    def measured(options, **view):
        [answer], arrays = viewed(
            client, dataset(data=cube, error=1) | dict(
                dataset=dict(type='pixel_spectra', data=cube, error=1)
                | options), moments(**view))
        return answer, *(arrays[x['array']] for x in answer['maps'])
    # The signal is the artefact; that of the mask of the light, the
    # galaxy, whatever its signal-to-noise ratio
    answer, flux, _ = measured({})
    assert (answer['mask'], answer['noise']) == ('signal', 'given')
    np.testing.assert_array_equal(np.isfinite(flux), artefact)
    answer, flux, velocity = measured(dict(mask=light))
    assert answer['mask'] == 'data'
    np.testing.assert_array_equal(np.isfinite(flux), galaxy)
    assert np.nanmedian(velocity) == pytest.approx(50, abs=3)
    # The noise is that of its errors: of 10, nothing is above 5
    _, flux, _ = measured(dict(error=10))
    assert np.isnan(flux).all()
    # Of values cut to the brightest, none is negative to measure the
    # noise from: those kept are the signal
    answer, flux, _ = measured(dict(data=cut, error=None))
    assert answer['mask'] == 'data'
    np.testing.assert_array_equal(np.isfinite(flux), artefact)
    # Of the channels chosen, without those of the artefact
    answer, _, velocity = measured({}, seed_snr=0, channels=[4, 6])
    assert answer['channels'] == [4, 6]
    assert np.nanmedian(velocity[galaxy]) == pytest.approx(50, abs=3)


def test_the_mask_of_some_channels_is_that_of_all_of_them(client, root):
    # A galaxy in channels 5 to 9, and in channels 0 and 1 a few voxels
    # as bright, too few beside those of the galaxy to be signal: also
    # where they are asked for without it
    values = np.zeros((11, 12, 12))
    values[5:10, 6:11, 6:11] = values[:2, 1:3, 1:3] = 30
    of = dataset(
        data=write_cube(root, 'cube.fits', values, **CHANNELS), error=1)
    _, arrays = viewed(
        client, of, moments('moment0', channels=[0, 4]),
        moments('moment0', channels=[0, 6]))
    assert np.isnan(arrays['0/data/moment0']).all()
    assert np.count_nonzero(np.isfinite(arrays['1/data/moment0'])) == 25


def test_a_map_of_a_dataset_is_without_the_values_a_fit_leaves_out(
        client, root):
    # Masked, or of an error of 0
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CDELT1=-1 / 3600, CTYPE2='DEC--TAN',
        CDELT2=1 / 3600) | SKY_REFERENCES)
    mask, error = np.ones((2, 3, 4))
    mask[0, 1] = error[2, 3] = 0
    pathlib.Path(root, 'study/data').mkdir(exist_ok=True)
    for name, values in dict(
            v=np.zeros((3, 4)), vmask=mask, verror=error).items():
        fits.writeto(
            pathlib.Path(root, f'study/data/{name}.fits'),
            values.astype(np.float32), header)
    of = dataset(type='pixel_moments', moment1=dict(
        data='data/v.fits', mask='data/vmask.fits',
        error='data/verror.fits', unit='m/s'))
    (seen, other), arrays = viewed(
        client, of, dict(view='planes', item='moment1'),
        dict(view='planes', item='moment0'))
    left_out = np.zeros((3, 4), bool)
    left_out[0, 1] = left_out[2, 3] = True
    np.testing.assert_array_equal(np.isnan(arrays['0/data']), left_out)
    # In the unit the fit has them in, not in that of their file
    assert seen['planes'][0]['unit'] == 'km s-1'
    assert other['problem'] == "no item 'moment0', only moment1"
