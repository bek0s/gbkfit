"""
The routes that draw the light of a galaxy without an observation: the
light in 3D, and the slices through it.
"""

import pathlib

import numpy as np
import pytest
import scipy.ndimage
from astropy.io import fits

from answers import read_arrays, rendered
from builders import RENDERED


NODES = [0, 2, 4, 6, 8, 10]

THIN = dict(
    type='continuum_thin_disk', name='thin', loose=False, tilted=False,
    rnodes=NODES, rptraits=dict(type='exponential'))

THICK = THIN | dict(
    type='continuum_thick_disk', name='thick',
    rhtraits=dict(type='sech2', zmax=10))


def values_of(name, **more):
    """Return the values of the parameters of a disk with a name."""
    return {f'{name}_{key}': value for key, value in (dict(
        xpos=0, ypos=0, posa=30, incl=60, rpt_a=1, rpt_s=3) | more).items()}


FLAT = values_of('thin')
WARPED = values_of(
    'thin', posa=[30, 30, 32, 35, 38, 40], incl=[60, 60, 58, 55, 52, 50])
PUFFED = values_of('thick', rht_s=1)


def drawn(client, kind, *components, **more):
    """
    Return the header and the arrays of a drawing of a galaxy with some
    components.
    """
    return read_arrays(rendered(
        client, f'galaxy-{kind}', dict(components=list(components)), **more))


def light_in(part, arrays):
    """Return the light of a volume or of an image of a sheet."""
    return part['brightest'] * (arrays[part['array']] / 255) ** 4


def map_at(client, x, y, *components, **more):
    """
    Return the brightness of a galaxy on the sky at some points (x, y;
    arcsec).
    """
    header, maps = drawn(client, 'maps', *components, size=512, **more)
    return scipy.ndimage.map_coordinates(
        maps['surface_brightness'],
        [(u - c) / header['pixel_scale'] + (header['size'] - 1) / 2
         for u, c in zip((y, x), header['centre'][::-1], strict=True)],
        order=1)


@pytest.mark.parametrize('subpixels', [1, 2])
def test_the_light_in_voxels_adds_up_to_the_map(client, subpixels):
    # With more lines of sight through a voxel, a column of voxels is
    # the mean of the finer pixels of a map
    of = dict(values=PUFFED)
    header, arrays = drawn(
        client, 'light', THICK, size=48, subpixels=subpixels, **of)
    assert header['sheets'] == []
    volume = header['volumes'][-1]
    light = volume['step'] * light_in(volume, arrays).sum(axis=0)
    ny, nx = light.shape
    size = max(nx, ny)
    _, maps = drawn(
        client, 'maps', THICK, size=size * subpixels,
        field_width=size * volume['step'], centre=[
            first + (size - 1) / 2 * volume['step']
            for first in volume['first'][:2]], **of)
    pixels = maps['surface_brightness'].reshape(
        size, subpixels, size, subpixels).mean(axis=(1, 3))
    assert pixels.max() > 0.5
    np.testing.assert_allclose(
        light, pixels[:ny, :nx], atol=0.01 * pixels.max())


def expect_sheet_on_sky(client, disk, values):
    """
    Expect that the sheet of a thin disk, lifted into space, is what the
    map of the disk on the sky shows.
    """
    header, arrays = drawn(client, 'light', disk, values=values, size=64)
    assert header['volumes'] == []
    [sheet] = header['sheets']
    image = sheet['images'][-1]
    step = image['step']
    light = light_in(image, arrays)
    rows, columns = np.indices(light.shape)
    x = image['first'][0] + step * columns
    y = image['first'][1] + step * rows
    radius = np.hypot(x, y)

    def of_rings(key):
        """Return the x and y of a vector of the ring at each pixel."""
        return [np.interp(
            radius, [ring['radius'] for ring in sheet['rings']],
            [ring[key][axis] for ring in sheet['rings']])
            for axis in range(2)]
    # Where each pixel is on the sky, and the area that it covers there
    on_sky = [
        centre + x * x_axis + y * y_axis
        for centre, x_axis, y_axis in zip(*(
            of_rings(key) for key in ('centre', 'x_axis', 'y_axis')),
            strict=True)]
    (x_up, x_right), (y_up, y_right) = (
        np.gradient(place, step) for place in on_sky)
    area = np.abs(x_right * y_up - x_up * y_right)
    # The disk ends at 10, and is too steep at its centre for a map
    whole = (radius > 1) & (radius < 9)
    expected = map_at(
        client, *(place[whole] for place in on_sky), disk, values=values)
    np.testing.assert_allclose(
        light[whole] / area[whole], expected, atol=0.02 * expected.max())


@pytest.mark.parametrize('values', [FLAT, WARPED])
def test_a_sheet_lies_where_its_disk_is_on_the_sky(client, values):
    expect_sheet_on_sky(client, THIN | dict(tilted=values is WARPED), values)


@pytest.fixture
def arms(root):
    """
    An image of a disk with two arms, at the origin of the sky. It is
    seen at the angles of FLAT.
    """
    # The pixels are 0.4 arcsec wide, x is to the west, y to the north
    y, x = 0.4 * (np.mgrid[:121, :121] - 60)
    posa, incl = np.radians(FLAT['thin_posa']), np.radians(FLAT['thin_incl'])
    along = np.cos(posa) * y - np.sin(posa) * x
    across = (np.cos(posa) * x + np.sin(posa) * y) / np.cos(incl)
    radius, angle = np.hypot(along, across), np.arctan2(across, along)
    light = np.exp(-radius / 3) * (1 + 0.8 * np.cos(2 * angle - radius))
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CRVAL1=0.0, CRPIX1=61.0, CDELT1=-0.4 / 3600,
        CUNIT1='deg', CTYPE2='DEC--TAN', CRVAL2=0.0, CRPIX2=61.0,
        CDELT2=0.4 / 3600, CUNIT2='deg'))
    (pathlib.Path(root) / 'study/data').mkdir(exist_ok=True)
    fits.writeto(
        f'{root}/study/data/arms.fits', light.astype(np.float32), header)
    return dict(
        type='image', file='data/arms.fits', size=[60, 60], step=0.4)


def test_the_light_of_an_image_lies_where_the_image_is(client, arms):
    # The image gives the scale of the disk
    flat, puffed = (
        {name: value for name, value in values.items()
         if not name.endswith('rpt_s')} for values in (FLAT, PUFFED))
    expect_sheet_on_sky(client, THIN | dict(rptraits=arms), flat)
    # The box of a thick disk holds all its light
    disk = THICK | dict(rptraits=arms)
    header, arrays = drawn(client, 'light', disk, values=puffed)
    volume = header['volumes'][-1]
    maps_header, maps = drawn(client, 'maps', disk, values=puffed, size=64)
    assert volume['step'] ** 3 * light_in(volume, arrays).sum() \
        == pytest.approx(
            maps_header['pixel_scale'] ** 2
            * maps['surface_brightness'].sum(), rel=0.03)


def test_the_light_has_no_edge_where_it_can_be_seen(client):
    # The page shows light down to 1e-4 of the brightest. A thick disk
    # goes on beyond its last ring.
    header, arrays = drawn(client, 'light', THICK, values=PUFFED, size=64)
    volume = header['volumes'][0]
    light = volume['step'] * light_in(volume, arrays)
    # The disk is widest along y, wider than its last ring
    assert light.shape[1] * volume['step'] > 24
    for axis in range(3):
        seen = light.sum(axis=axis)
        edge = max(
            seen[0].max(), seen[-1].max(), seen[:, 0].max(),
            seen[:, -1].max())
        assert 0 < edge < 2e-4 * seen.max()


def test_a_part_of_a_galaxy_comes_with_the_light_around_it(client):
    of = dict(values=FLAT | PUFFED | dict(thick_rht_s=3), size=64)
    low = [-1, -2, -3]
    header, arrays = drawn(
        client, 'light', THICK, THIN, part=dict(low=low, high=[3, 2, 1]),
        **of)
    [sheet] = header['sheets']
    for around, inside in (header['volumes'], sheet['images']):
        widths = [
            grid['step'] * np.array(arrays[grid['array']].shape)
            for grid in (around, inside)]
        assert np.all(widths[0] > 2 * widths[1])
    around, inside = header['volumes']
    assert arrays[inside['array']].shape == (64, 64, 64)
    assert inside['step'] == pytest.approx(4 / 64)
    np.testing.assert_allclose(
        np.array(inside['first']) - inside['step'] / 2, low)
    # Both volumes have the same light at the same place
    points = np.array([[1, 1, 0], [2, 1, -1], [0, -1.5, -2.5]])
    np.testing.assert_allclose(*(
        scipy.ndimage.map_coordinates(
            light_in(volume, arrays),
            ((points - volume['first']) / volume['step']).T[::-1], order=1)
        for volume in (around, inside)), rtol=0.15)
    # A part without light in it
    header, _ = drawn(
        client, 'light', THICK, THIN,
        part=dict(low=[90, 0, 0], high=[91, 1, 1]), **of)
    assert len(header['volumes']) == 1
    assert len(header['sheets'][0]['images']) == 1


def test_the_light_says_how_bright_the_galaxy_is_on_the_sky(client):
    of = dict(values=FLAT | PUFFED)
    _, maps = drawn(client, 'maps', THICK, THIN, size=128, **of)
    for component, name in (
            (None, 'surface_brightness'),
            ('thick', 'thick/surface_brightness')):
        header, _ = drawn(
            client, 'light', THICK, THIN, component=component, **of)
        assert header['brightest'] == pytest.approx(
            maps[name].max(), rel=1e-2)
    # A thin disk that is edge-on shows no light on the sky
    header, _ = drawn(client, 'light', THIN, values=FLAT | dict(thin_incl=90))
    [sheet] = header['sheets']
    assert header['brightest'] == sheet['images'][-1]['brightest']


def test_a_component_is_drawn_alone(client):
    of = dict(values=PUFFED | FLAT, size=32)
    whole, _ = drawn(client, 'light', THICK, THIN, **of)
    assert len(whole['sheets']) == 1 and whole['volumes']
    thick, _ = drawn(client, 'light', THICK, THIN, component='thick', **of)
    assert thick['sheets'] == [] and thick['volumes'] == whole['volumes']
    thin, _ = drawn(client, 'light', THICK, THIN, component='thin', **of)
    assert thin['sheets'] == whole['sheets'] and thin['volumes'] == []
    slices = [
        drawn(client, 'slices', THICK, THIN, component=component, **of)
        for component in (None, 'thick', 'thin')]
    planes = [arrays['slices'][0] for _, arrays in slices]
    np.testing.assert_allclose(planes[0], planes[1] + planes[2], rtol=1e-5)
    # A disk without thickness has light only in its plane
    assert slices[2][0]['heights'] == [0]


def test_the_light_of_a_galaxy_away_from_the_origin_is_the_same(client):
    # The positions are relative to the centre of the galaxy
    seen = []
    for x, y in ((0, 0), (343, -294)):
        at = dict(xpos=x, ypos=y)
        of = dict(size=32, values=values_of('thin', **at) | values_of(
            'thick', rht_s=1, **at))
        header, arrays = drawn(client, 'light', THICK, THIN, **of)
        volume = header['volumes'][-1]
        [sheet] = header['sheets']
        slices_header, slices = drawn(client, 'slices', THICK, THIN, **of)
        assert slices_header['centre'] == [x, y]
        seen.append((
            volume['first'], light_in(volume, arrays),
            light_in(sheet['images'][-1], arrays),
            sheet['rings'][-1]['centre'], slices['slices']))
    for origin, away in zip(*seen, strict=True):
        np.testing.assert_allclose(away, origin, rtol=2e-2, atol=2e-3)


def test_a_galaxy_without_light_is_drawn_empty(client):
    of = dict(values=PUFFED | FLAT | dict(thick_rpt_a=0, thin_rpt_a=0))
    header, arrays = drawn(client, 'light', THICK, THIN, **of)
    assert header['volumes'] == header['sheets'] == [] and arrays == {}
    header, arrays = drawn(client, 'slices', THICK, THIN, **of)
    assert header['heights'] == [0] and not arrays['slices'].any()


@pytest.mark.parametrize('kind', ['light', 'slices'])
def test_only_a_component_with_light_can_be_drawn(client, kind):
    response = rendered(client, f'galaxy-{kind}', RENDERED, component='dust')
    assert response.status_code == 422
    assert response.json()['detail'] == (
        "the galaxy has no component that emits light named dust")


def test_the_light_is_sent_compressed(client):
    response = rendered(client, 'galaxy-light', RENDERED)
    assert response.headers['content-encoding'] == 'gzip'
    assert int(response.headers['content-length']) < len(response.content) / 3


def test_the_slices_are_parallel_to_the_plane_of_a_galaxy(client):
    of = dict(values=PUFFED | FLAT, size=96)
    header, arrays = drawn(client, 'slices', THICK, THIN, **of)
    slices, step = arrays['slices'], header['pixel_scale']
    assert slices.shape == (3, 96, 96) and header['centre'] == [0, 0]
    # Faint light reaches the corners of the field
    assert np.all(slices > 0)
    _, maps = drawn(client, 'maps', THICK, THIN, view='face-on', **of)
    # A layer of a sech2 disk with a scale height of 1 has this part of
    # its light. The disk without thickness is in the first slice.
    parts = [
        (np.tanh(z + step / 2) - np.tanh(z - step / 2)) / 2
        for z in header['heights']]
    for found, part, thin in zip(slices, parts, (1, 0, 0), strict=True):
        expected = part * maps['thick/surface_brightness'] \
            + thin * maps['thin/surface_brightness']
        np.testing.assert_allclose(
            found, expected, atol=0.05 * expected.max())
    # The light of the thick disk falls to a half at a height of 0.88,
    # and to a tenth at 1.82
    header, _ = drawn(client, 'slices', THICK, THIN, component='thick', **of)
    assert header['heights'] == pytest.approx([0, 0.88, 1.82], abs=step)
