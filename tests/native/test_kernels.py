"""
Tests for the native (C++/CUDA) kernels, called through the driver
backends. Every test runs once per available driver.

Kernel outputs are compared against reference outputs stored in
tests/data/native_kernels. All drivers share the same references.
After an intended change in behaviour, regenerate them with:

    pytest tests/native --force-regen
"""

import pathlib

import numpy as np
import pytest
import scipy.integrate
import scipy.special

from gbkfit.model.components import traits
from gbkfit.model.components._nodal import MAX_TRAITS


DTYPE = np.float32

DATA_DIR = pathlib.Path(__file__).parents[1] / 'data'


@pytest.fixture
def original_datadir():
    """
    Read and write the reference outputs of this module in tests/data.
    """
    return DATA_DIR / 'native_kernels'


@pytest.fixture
def host_and_cuda():
    """The host and the CUDA driver, in one process."""
    import cupy
    from gbkfit.driver import DriverCuda
    from gbkfit.driver import DriverHost
    if not cupy.cuda.is_available():
        pytest.skip("no CUDA device found")
    return DriverHost(), DriverCuda()


class Memory:
    """Copies arrays between the host and the memory of a driver."""

    def __init__(self, driver):
        self._driver = driver

    def to_device(self, array):
        if array is None:
            return None
        return self._driver.mem_copy_h2d(np.ascontiguousarray(array))

    def to_host(self, array):
        return np.array(self._driver.mem_copy_d2h(array))


def smooth_cube(shape):
    """A deterministic, smoothly varying test cube."""
    z, y, x = np.indices(shape, dtype=DTYPE)
    return np.sin(0.3 * x) * np.cos(0.2 * y) + 0.1 * z + 1


def check_against_reference(ndarrays_regression, basename, arrays):
    """
    Compare arrays with their stored reference, to float32 precision.
    """
    tolerances = {
        name: dict(rtol=1e-5, atol=1e-5 * float(np.abs(array).max()))
        for name, array in arrays.items()}
    ndarrays_regression.check(
        arrays, basename=basename, tolerances=tolerances)


@pytest.mark.cuda
def test_the_drivers_have_native_classes_of_their_own(host_and_cuda):
    for driver in host_and_cuda:
        grid = driver.native_class('Grid', DTYPE)
        assert grid.__module__.endswith(f'_{driver.type()}')


def test_fft_convolve(driver, ndarrays_regression):
    memory = Memory(driver)
    shape = (16, 24, 32)
    kernel = np.zeros(shape, DTYPE)
    kernel[8, 12, 16] = 0.5
    kernel[9, 12, 16] = 0.25
    kernel[8, 13, 17] = 0.25
    data = memory.to_device(smooth_cube(shape))
    driver.fft(DTYPE).convolution(kernel, shape)(data)
    check_against_reference(
        ndarrays_regression, 'fft_convolve',
        dict(result=memory.to_host(data)))


def test_fft_convolve_channels(driver):
    # Each channel by one image is the cube by the image at the first
    # channel (the centre of a kernel)
    memory = Memory(driver)
    fft = driver.fft(DTYPE)
    shape = (16, 24, 32)
    kernel = np.zeros(shape, DTYPE)
    kernel[0, :3, :2] = [[0.4, 0.1], [0.2, 0.1], [0.1, 0.1]]
    channels = memory.to_device(smooth_cube(shape))
    cube = memory.to_device(smooth_cube(shape))
    fft.convolution(kernel[:1], shape, axes=(1, 2))(channels)
    fft.convolution(kernel, shape)(cube)
    np.testing.assert_allclose(
        memory.to_host(channels), memory.to_host(cube), rtol=1e-5)


def test_cube_downscale(driver, ndarrays_regression):
    memory = Memory(driver)
    cubes = driver.native_class('Cubes', DTYPE)()
    cube_hi = memory.to_device(smooth_cube((40, 60, 80)))
    cube_lo = memory.to_device(np.zeros((20, 20, 20), DTYPE))
    cubes.downscale((4, 3, 2), (0, 0, 0), cube_hi, cube_lo)
    check_against_reference(
        ndarrays_regression, 'dcube_downscale',
        dict(result=memory.to_host(cube_lo)))


def test_cube_means(driver):
    # Pixels of a cube take the means of the points of a finer one over
    # them, added to what they have before, as much as their share
    memory = Memory(driver)
    cubes = driver.native_class('Cubes', DTYPE)()
    rng = np.random.default_rng(1)
    src, before = rng.random((3, 7, 9)), rng.random((3, 4, 2))
    dst, share = rng.random((3, 8, 6)), rng.random((4, 2))
    x_weights, y_weights = rng.random((2, 9)), rng.random((4, 7))
    y_weights[1, :5] = 0
    expected = dst.copy()
    pixels = expected[:, 3:7, 4:6]
    pixels[...] = (1 - share) * pixels + share * (
        before + y_weights @ src @ x_weights.T)
    out = memory.to_device(dst.astype(DTYPE))
    cubes.means(
        (4, 3), *(memory.to_device(array.astype(DTYPE)) for array in (
            x_weights, y_weights, share, src, before)), out)
    np.testing.assert_allclose(memory.to_host(out), expected, rtol=1e-5)
    with pytest.raises(ValueError, match="do not fit"):
        cubes.means(
            (5, 3), *(memory.to_device(array.astype(DTYPE)) for array in (
                x_weights, y_weights, share, src, before)), out)


def test_arrays_are_checked(driver):
    # The native modules check the dtype, layout, device and shapes of
    # their arrays, instead of reading them as raw memory or converting
    # them to temporary copies (which would lose the outputs)
    memory = Memory(driver)
    cubes = driver.native_class('Cubes', DTYPE)()
    cube_hi = memory.to_device(smooth_cube((40, 60, 80)))

    def downscale_into(cube_lo, scale=(4, 3, 2)):
        cubes.downscale(scale, (0, 0, 0), cube_hi, cube_lo)

    with pytest.raises(TypeError, match="incompatible"):
        downscale_into(memory.to_device(np.zeros((20, 20, 20), np.float64)))
    with pytest.raises(TypeError, match="incompatible"):
        downscale_into(memory.to_device(
            np.zeros((20, 20, 40), DTYPE))[:, :, ::2])
    with pytest.raises(ValueError, match="does not fit"):
        downscale_into(memory.to_device(np.zeros((20, 20, 20), DTYPE)),
                       scale=(4, 4, 4))


def test_arrays_on_another_device_are_rejected(driver):
    # Apart from the other checks, which do not need cupy on the host
    memory = Memory(driver)
    cubes = driver.native_class('Cubes', DTYPE)()
    cube_hi = memory.to_device(smooth_cube((40, 60, 80)))
    with pytest.raises(TypeError, match="incompatible"):
        cubes.downscale(
            (4, 3, 2), (0, 0, 0), cube_hi,
            _array_on_other_device(driver, (20, 20, 20)))


def _array_on_other_device(driver, shape):
    """
    An array in host memory for cuda, and in device memory for host.
    """
    if driver.type() == 'cuda':
        return np.zeros(shape, DTYPE)
    cupy = pytest.importorskip('cupy')
    return cupy.zeros(shape, DTYPE)


# Wider than the tiles of spectra that the host kernels copy (128
# pixels), so that each row also has a partial tile
SPECTRA_SHAPE = (40, 3, 130)


def gaussian_lines(amplitude, centre, sigma):
    """
    A cube of the shape SPECTRA_SHAPE of Gaussian lines of the given
    amplitude, centre and dispersion (in channels; arrays of the shape
    of a channel), sampled at the centres of the channels. The lines of
    the first column are faint, to be masked.
    """
    z = np.arange(SPECTRA_SHAPE[0])[:, None, None]
    amplitude = np.where(np.arange(SPECTRA_SHAPE[2]) == 0, 1e-3, amplitude)
    return amplitude * np.exp(-0.5 * ((z - centre) / sigma) ** 2)


def line_shapes():
    """
    The amplitudes, centres and dispersions (channels) of test lines.
    """
    y, x = np.indices(SPECTRA_SHAPE[1:])
    return 1 + 0.01 * x, 15 + 5 * np.sin(0.1 * x + y), 2 + 0.02 * x + y / 2


@pytest.mark.parametrize('zero', [-100, 15000])
def test_moments(driver, zero):
    # The moments of skewed lines, with weights, against those computed
    # here in double precision, as precise near velocity 0 as far from
    # it (15000 km/s: the cz of a galaxy at z = 0.05)
    memory = Memory(driver)
    moments = driver.native_class('Moments', DTYPE)()
    amplitude, centre, sigma = line_shapes()
    cube = gaussian_lines(amplitude, centre, sigma) \
        + gaussian_lines(0.3 * amplitude, centre + 6, sigma)
    weights = smooth_cube(SPECTRA_SHAPE)
    orders = (0, 1, 2, 3, 4)
    maps_shape = (len(orders),) + SPECTRA_SHAPE[1:]
    mmaps_d = memory.to_device(np.zeros(maps_shape, DTYPE))
    mmaps_m = memory.to_device(np.zeros(SPECTRA_SHAPE[1:], DTYPE))
    mmaps_w = memory.to_device(np.zeros(SPECTRA_SHAPE[1:], DTYPE))
    step = 5
    moments.evaluate(
        step, zero,
        memory.to_device(cube.astype(DTYPE)), memory.to_device(weights),
        0.1, memory.to_device(np.array(orders, np.int32)),
        mmaps_d, mmaps_m, mmaps_w)

    v = zero + step * np.arange(SPECTRA_SHAPE[0])[:, None, None]
    m0 = np.sum(cube, axis=0) * step
    m1 = np.sum(cube * v, axis=0) * step / m0
    central = {
        k: np.sum(cube * (v - m1) ** k, axis=0) * step / m0
        for k in (2, 3, 4)}
    expected = [m0, m1, np.sqrt(central[2]), central[3], central[4]]
    expected_w = np.sum(weights * cube, axis=0) * step / m0
    # The faint lines are masked: 0 in the mask, and NaN from moment 1
    # (moment 0, their flux, keeps its value)
    valid = m0 > 0.1
    assert valid.sum() == valid.size - SPECTRA_SHAPE[1]
    np.testing.assert_array_equal(memory.to_host(mmaps_m), valid)
    result = memory.to_host(mmaps_d)
    np.testing.assert_allclose(result[0][~valid], m0[~valid], rtol=1e-5)
    for order, expected_map in zip(orders, expected):
        if order > 0:
            assert np.isnan(result[order][~valid]).all()
        # Moment 1 to a thousandth of a channel, the others relative to
        # their largest value
        if order == 1:
            tolerance = dict(rtol=0, atol=1e-3 * step)
        else:
            tolerance = dict(
                rtol=1e-4, atol=1e-4 * np.abs(expected_map[valid]).max())
        np.testing.assert_allclose(
            result[order][valid], expected_map[valid], **tolerance)
    # The weights: their flux-weighted mean (their plain mean if masked)
    result_w = memory.to_host(mmaps_w)
    np.testing.assert_allclose(result_w[valid], expected_w[valid], rtol=1e-5)
    np.testing.assert_allclose(
        result_w[~valid], weights.mean(axis=0)[~valid], rtol=1e-5)


@pytest.mark.parametrize('orders, masked', [((0, 1), False), ((0, 1, 2), True)])
def test_moments_mask_negative_variances(driver, orders, masked):
    # A spectrum whose variance is negative (e.g. the faint ringing of a
    # convolution) has no dispersion: it is masked if the orders need it
    # (NaN from order 1; moment 0, its flux, keeps its value)
    memory = Memory(driver)
    moments = driver.native_class('Moments', DTYPE)()
    cube = np.array([[[1, -1]], [[2, 3]], [[1, -1]]], DTYPE)
    mmaps_d = memory.to_device(np.zeros((len(orders), 1, 2), DTYPE))
    mmaps_m = memory.to_device(np.zeros((1, 2), DTYPE))
    moments.evaluate(
        1, -1, memory.to_device(cube), None, 0.1,
        memory.to_device(np.array(orders, np.int32)), mmaps_d, mmaps_m, None)
    np.testing.assert_array_equal(memory.to_host(mmaps_m), [[1, not masked]])
    result = memory.to_host(mmaps_d)
    assert np.isfinite(result[:, 0, 0]).all()
    assert np.isfinite(result[0, 0, 1])
    assert np.isnan(result[1:, 0, 1]).all() == masked


def test_moments_need_weight_maps_with_weights(driver):
    # Else the weights of the moments would be written to no array
    memory = Memory(driver)
    moments = driver.native_class('Moments', DTYPE)()
    cube = memory.to_device(smooth_cube(SPECTRA_SHAPE))
    with pytest.raises(ValueError, match="mmaps_w is required"):
        moments.evaluate(
            1, 0, cube, cube, 0.1,
            memory.to_device(np.array([0], np.int32)),
            memory.to_device(np.zeros((1,) + SPECTRA_SHAPE[1:], DTYPE)),
            memory.to_device(np.zeros(SPECTRA_SHAPE[1:], DTYPE)), None)


def test_moments_gaussian(driver):
    # Gaussian lines are fitted exactly: their flux, velocity and
    # dispersion, in the units of the spectral axis
    memory = Memory(driver)
    moments = driver.native_class('Moments', DTYPE)()
    amplitude, centre, sigma = line_shapes()
    cube = gaussian_lines(amplitude, centre, sigma)
    mmaps_d = memory.to_device(np.zeros((3,) + SPECTRA_SHAPE[1:], DTYPE))
    mmaps_m = memory.to_device(np.zeros(SPECTRA_SHAPE[1:], DTYPE))
    step, zero = 5, 1000
    moments.evaluate_gaussian(
        step, zero, memory.to_device(cube.astype(DTYPE)),
        0.1, memory.to_device(np.array([0, 1, 2], np.int32)),
        mmaps_d, mmaps_m, hermite=False)

    expected = [
        amplitude * sigma * np.sqrt(2 * np.pi) * step,
        zero + step * centre,
        step * sigma]
    valid = memory.to_host(mmaps_m).astype(bool)
    assert valid.sum() == valid.size - SPECTRA_SHAPE[1]
    assert not valid[:, 0].any()
    result = memory.to_host(mmaps_d)
    # The masked spectra: their flux as moment 0, and NaN from moment 1
    np.testing.assert_allclose(
        result[0][~valid], (cube.sum(axis=0) * step)[~valid], rtol=1e-5)
    for order, expected_map in enumerate(expected):
        result_map = result[order]
        if order > 0:
            assert np.isnan(result_map[~valid]).all()
        np.testing.assert_allclose(
            result_map[valid], expected_map[valid], rtol=1e-3)


def bilinear(data, x, y, outside):
    """
    Return the bilinear interpolation of each plane of data (n, sy, sx)
    at the points (x, y) of the pixel coordinates of its grid (each of
    shape (ny, nx)), with the value outside off the grid: (n, ny, nx).
    """
    n, sy, sx = data.shape
    # A point far off the grid has the value just off it
    x, y = np.clip(x, -2, sx + 1), np.clip(y, -2, sy + 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    value = np.zeros((n,) + x.shape)
    for dy in (0, 1):
        for dx in (0, 1):
            xs, ys = x0 + dx, y0 + dy
            inside = (xs >= 0) & (ys >= 0) & (xs < sx) & (ys < sy)
            weight = (fx if dx else 1 - fx) * (fy if dy else 1 - fy)
            pixels = data[:, np.clip(ys, 0, sy - 1), np.clip(xs, 0, sx - 1)]
            value += weight * np.where(inside, pixels, outside)
    return value


def lens_composite_expected(
        source_x, source_y, emission, transmission, behind, nz, shape):
    """
    Return the light that leaves a plane toward the viewer (see the
    native lens_composite), nz channels of the given shape (ny, nx), in
    numpy: the emission plus the mean over the sub-channels of each
    channel of the transmission times the light from behind, the
    emission and the transmission at the position of each pixel on the
    plane (0 light and a transmission of 1 off it; neither for a ray not
    traced), without positions at the pixel itself.
    """
    if source_x is None:
        source_y, source_x = np.indices(shape, dtype=float)
    traced = ~(np.isnan(source_x) | np.isnan(source_y))
    x, y = np.where(traced, source_x, 0), np.where(traced, source_y, 0)
    value = np.zeros((nz,) + shape)
    if emission is not None:
        value += np.where(traced, bilinear(emission, x, y, 0), 0)
    if behind is not None:
        through = 1 if transmission is None \
            else np.where(traced, bilinear(transmission, x, y, 1), 1)
        value += (through * behind).reshape(
            (nz, -1) + shape).mean(axis=1)
    return value


def lens_composite_case(rng, nz, subchannels, traced):
    """
    Return the arrays of a case of lens_composite (on the host, in
    DTYPE): the positions of the pixels of an image of 7 x 9 pixels on a
    plane of 6 x 8 pixels (across it and beyond, with a ray not traced
    and one far off it; None without positions, on the image grid), the
    emission (nz channels), the transmission and the light from behind
    (nz times the sub-channels).
    """
    ny, nx = 7, 9
    sy, sx = (6, 8) if traced else (ny, nx)
    source_x = source_y = None
    if traced:
        source_y, source_x = np.meshgrid(
            np.linspace(-1.5, sy + 0.5, ny), np.linspace(-1.5, sx + 0.5, nx),
            indexing='ij')
        source_x[3, 4] = np.nan
        source_y[2, 5] = np.nan
        source_x[5, 1] = 1e30
        source_x, source_y = source_x.astype(DTYPE), source_y.astype(DTYPE)
    nrows = nz * subchannels
    return dict(
        source_x=source_x, source_y=source_y,
        emission=rng.uniform(0, 1, (nz, sy, sx)).astype(DTYPE),
        transmission=rng.uniform(0, 1, (nrows, sy, sx)).astype(DTYPE),
        behind=rng.uniform(0, 1, (nrows, ny, nx)).astype(DTYPE))


@pytest.mark.parametrize('subchannels', [1, 3])
@pytest.mark.parametrize('traced', [True, False])
@pytest.mark.parametrize('given', [
    ('emission', 'transmission', 'behind'), ('emission',),
    ('emission', 'behind'), ('transmission', 'behind'), ('behind',)])
def test_lens_composite(driver, subchannels, traced, given):
    # The light that leaves a plane toward the viewer: its emission plus
    # the light from behind through its transmission, both at the
    # position of each pixel on the plane, averaged over the
    # sub-channels of each channel (see lens_composite_expected)
    memory = Memory(driver)
    lensing = driver.native_class('Lensing', DTYPE)()
    nz = 2
    case = lens_composite_case(
        np.random.default_rng(3), nz, subchannels, traced)
    for name in ('emission', 'transmission', 'behind'):
        if name not in given:
            case[name] = None
    out = memory.to_device(np.full((nz, 7, 9), -1, DTYPE))
    lensing.composite(
        **{name: memory.to_device(value) for name, value in case.items()},
        out=out)
    expected = lens_composite_expected(**case, nz=nz, shape=(7, 9))
    np.testing.assert_allclose(
        memory.to_host(out), expected, rtol=1e-6, atol=1e-6)


def test_lens_composite_in_place(driver):
    # Without sub-channels, the light that leaves a plane can replace
    # that from behind it, in place (each pixel is read before it is
    # written)
    memory = Memory(driver)
    lensing = driver.native_class('Lensing', DTYPE)()
    case = lens_composite_case(np.random.default_rng(4), 2, 1, True)
    expected = lens_composite_expected(**case, nz=2, shape=(7, 9))
    device = {name: memory.to_device(value) for name, value in case.items()}
    lensing.composite(**device, out=device['behind'])
    np.testing.assert_allclose(
        memory.to_host(device['behind']), expected, rtol=1e-6, atol=1e-6)


@pytest.mark.cuda
def test_lens_composite_on_the_host_and_cuda(host_and_cuda):
    # The two drivers composite one case alike (in float64, to rounding)
    rng = np.random.default_rng(5)
    case = {
        name: None if value is None else value.astype(np.float64)
        for name, value in lens_composite_case(rng, 3, 4, True).items()}
    outs = []
    for driver in host_and_cuda:
        memory = Memory(driver)
        out = memory.to_device(np.zeros((3, 7, 9)))
        driver.native_class('Lensing', np.float64)().composite(
            **{name: memory.to_device(v) for name, v in case.items()},
            out=out)
        outs.append(memory.to_host(out))
    np.testing.assert_allclose(outs[1], outs[0], rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize('change, message', [
    (dict(emission=(3, 6, 8)), "emission must have the channels of out"),
    (dict(behind=(5, 7, 9)), "behind must have shape"),
    (dict(transmission=(2, 6, 8)), "transmission must be on the grid"),
    (dict(source_y=None), "source_x and source_y are given together"),
    (dict(source_x=(7, 8), source_y=(7, 8)), "source_x must have shape"),
    (dict(source_x=None, source_y=None),
     "without positions, the plane must be on the grid of out"),
    (dict(behind=None), "a transmission needs the light from behind")])
def test_lens_composite_is_checked(driver, change, message):
    # What the kernel cannot composite is an error, not a read out of
    # bounds: arrays of other shapes are replaced
    memory = Memory(driver)
    lensing = driver.native_class('Lensing', DTYPE)()
    case = lens_composite_case(np.random.default_rng(6), 2, 2, True)
    case |= {
        name: None if shape is None else np.zeros(shape, DTYPE)
        for name, shape in change.items()}
    with pytest.raises(ValueError, match=message):
        lensing.composite(
            **{name: memory.to_device(v) for name, v in case.items()},
            out=memory.to_device(np.zeros((2, 7, 9), DTYPE)))


def test_lens_composite_in_place_needs_one_subchannel(driver):
    memory = Memory(driver)
    lensing = driver.native_class('Lensing', DTYPE)()
    case = lens_composite_case(np.random.default_rng(7), 1, 2, True)
    device = {name: memory.to_device(value) for name, value in case.items()}
    with pytest.raises(ValueError, match="out can be behind only"):
        lensing.composite(**device, out=device['behind'][:1])


@pytest.mark.parametrize('dust, lines', [
    (True, True), (True, False), (False, True), (False, False)])
def test_transfer_transmission(driver, dust, lines):
    # The transmission of the column of each spaxel at each row: that of
    # the dust of each cube of opacity, at the ratio of the row, and of
    # the lines at the row
    memory = Memory(driver)
    transfer = driver.native_class('Transfer', DTYPE)()
    rng = np.random.default_rng(8)
    nrows, ncubes, shape = 5, 3, (4, 6)
    front = rng.uniform(0, 2, (ncubes,) + shape).astype(DTYPE)
    ratios = rng.uniform(0.5, 2, (nrows, ncubes)).astype(DTYPE)
    tau = rng.uniform(0, 2, (nrows,) + shape).astype(DTYPE)
    depth = np.zeros((nrows,) + shape)
    if dust:
        depth += np.einsum('rk,kyx->ryx', ratios, front)
    if lines:
        depth += tau
    out = memory.to_device(np.full((nrows,) + shape, -1, DTYPE))
    transfer.transmission(
        opacity_front=memory.to_device(front) if dust else None,
        ratios=memory.to_device(ratios) if dust else None,
        tau=memory.to_device(tau) if lines else None, out=out)
    np.testing.assert_allclose(memory.to_host(out), np.exp(-depth), rtol=1e-6)


@pytest.mark.parametrize('arrays, message', [
    (dict(opacity_front=(3, 4, 6)), "given together"),
    (dict(opacity_front=(3, 4, 5), ratios=(5, 3)),
     "opacity_front must have shape"),
    (dict(opacity_front=(5, 4, 6), ratios=(5, 5)),
     "opacity_front must have shape"),
    (dict(opacity_front=(3, 4, 6), ratios=(4, 3)), "ratios must have shape"),
    (dict(tau=(4, 4, 6)), "tau must have the shape of out")])
def test_transfer_transmission_is_checked(driver, arrays, message):
    memory = Memory(driver)
    transfer = driver.native_class('Transfer', DTYPE)()
    arguments = dict(opacity_front=None, ratios=None, tau=None) | {
        name: memory.to_device(np.zeros(shape, DTYPE))
        for name, shape in arrays.items()}
    with pytest.raises(ValueError, match=message):
        transfer.transmission(
            **arguments, out=memory.to_device(np.zeros((5, 4, 6), DTYPE)))


@pytest.mark.parametrize('method', ['moments', 'gaussian'])
def test_moments_mask_by_the_flux_in_the_units_of_the_axis(driver, method):
    # The spectra whose moment 0 (their flux, in the units of the
    # spectral axis: channels of 5 here) is not above the cutoff are
    # masked, with either method
    memory = Memory(driver)
    moments = driver.native_class('Moments', DTYPE)()
    step, cutoff = 5, 1.0
    flux = np.array([0.5, 2.0, 0.9, 1.1]) * cutoff
    sigma = 3
    z = np.arange(40)[:, None, None]
    amplitude = flux / (sigma * np.sqrt(2 * np.pi) * step)
    cube = amplitude * np.exp(-0.5 * ((z - 20) / sigma) ** 2)
    mmaps_d = memory.to_device(np.zeros((1, 1, 4), DTYPE))
    mmaps_m = memory.to_device(np.zeros((1, 4), DTYPE))
    orders = memory.to_device(np.array([0], np.int32))
    args = (step, 0, memory.to_device(cube.astype(DTYPE)))
    if method == 'moments':
        moments.evaluate(
            *args, None, cutoff, orders, mmaps_d, mmaps_m, None)
    else:
        moments.evaluate_gaussian(
            *args, cutoff, orders, mmaps_d, mmaps_m, hermite=False)
    np.testing.assert_array_equal(memory.to_host(mmaps_m), [[0, 1, 0, 1]])
    np.testing.assert_allclose(
        memory.to_host(mmaps_d)[0, 0, [1, 3]], flux[[1, 3]], rtol=1e-4)


def _residual_inputs():
    """
    Observed and model data, errors, mask and weights for a residual.
    """
    n = 1000
    i = np.arange(n, dtype=DTYPE)
    return dict(
        obs_d=np.sin(0.01 * i) + 1,
        obs_e=np.cos(0.02 * i) + 1.5,
        obs_m=(i % 7 != 0).astype(DTYPE),
        mdl_d=np.sin(0.011 * i) + 1,
        mdl_w=np.cos(0.005 * i) ** 2)


def residual(
        driver, inputs, weight, missing, limit=(np.nan, np.nan),
        noise=(1.0, 0.0)):
    """
    The residual of the native objective, on the host, with the noise of
    the given scale and jitter.
    """
    memory = Memory(driver)
    objective = driver.native_class('Objective', DTYPE)()
    result = memory.to_device(np.zeros(1000, DTYPE))
    objective.residual(
        **{k: memory.to_device(v) for k, v in inputs.items()},
        weight=weight, missing=missing, limit=limit[0],
        limit_error=limit[1], scale=noise[0], jitter=noise[1], res=result)
    return memory.to_host(result)


def test_residual(driver):
    # (model - data) / error, times the weights of the model and of the
    # item, and the data mask
    inputs = _residual_inputs()
    expected = (inputs['mdl_d'].astype(float) - inputs['obs_d']) \
        / inputs['obs_e'] * inputs['mdl_w'] * inputs['obs_m'] * 0.7
    np.testing.assert_allclose(
        residual(driver, inputs, 0.7, 3.0), expected, rtol=1e-5, atol=1e-6)


def test_residual_of_masked_data_and_missing_model_values(driver):
    # Values the data mask have no residual (their data can be NaN);
    # where the data have a value but the model none (NaN, e.g. the
    # velocity of a spectrum without flux), it is the missing residual
    # times the weight of the item
    inputs = _residual_inputs()
    masked = inputs['obs_m'] == 0
    missing = ~masked & (np.arange(1000) % 11 == 0)
    inputs['obs_d'][masked] = np.nan
    inputs['mdl_d'][missing | (np.arange(1000) % 13 == 0) & masked] = np.nan
    result = residual(driver, inputs, 0.7, 3.0)
    np.testing.assert_array_equal(result[masked], 0)
    np.testing.assert_allclose(result[missing], 3.0 * 0.7)
    assert np.isfinite(result).all()


def test_residual_with_a_fitted_noise(driver):
    # (model - data) / sqrt((scale error)^2 + jitter^2), also for tiny
    # errors (e.g. 1e-20 erg/s/cm^2/A), whose squares are below the
    # smallest float32
    inputs = _residual_inputs()
    noise = np.hypot(1.3 * inputs['obs_e'].astype(float), 0.4)
    expected = (inputs['mdl_d'].astype(float) - inputs['obs_d']) / noise \
        * inputs['mdl_w'] * inputs['obs_m'] * 0.7
    np.testing.assert_allclose(
        residual(driver, inputs, 0.7, 3.0, noise=(1.3, 0.4)), expected,
        rtol=1e-5, atol=1e-6)
    tiny = inputs | {
        key: inputs[key] * DTYPE(1e-20) for key in ('obs_d', 'obs_e', 'mdl_d')}
    np.testing.assert_allclose(
        residual(driver, tiny, 0.7, 3.0, noise=(1.3, 0.4e-20)), expected,
        rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('noise', [(1.0, 0.0), (1.3, 0.4)])
def test_residual_of_upper_limits(driver, noise):
    # Masked values with a limit L and the noise s of its error e are
    # below it: sqrt(-2 log Phi((L - m) / s)) times the weights of the
    # model and of the item, for models far below and far above the
    # limit too (0 where the model has no value)
    inputs = _residual_inputs()
    masked = inputs['obs_m'] == 0
    inputs['obs_d'][masked] = np.nan
    inputs['mdl_d'] = np.linspace(-40, 60, 1000).astype(DTYPE)
    inputs['mdl_d'][np.arange(1000) % 13 == 0] = np.nan
    result = residual(
        driver, inputs, 0.7, 3.0, limit=(2.0, 0.8), noise=noise)
    z = (2.0 - inputs['mdl_d'].astype(float)) / np.hypot(
        noise[0] * 0.8, noise[1])
    expected = np.nan_to_num(np.sqrt(-2 * scipy.special.log_ndtr(z))) \
        * inputs['mdl_w'] * 0.7
    np.testing.assert_allclose(
        result[masked], expected[masked], rtol=1e-5, atol=1e-6)


def residual_sum(driver, values, squared):
    memory = Memory(driver)
    objective = driver.native_class('Objective', DTYPE)()
    total = memory.to_device(np.zeros(1, np.float64))
    objective.residual_sum(
        memory.to_device(values.astype(DTYPE)), squared, total)
    return memory.to_host(total)[0]


def test_residual_sum(driver):
    values = np.linspace(-1, 1, 1000, dtype=DTYPE)
    assert residual_sum(driver, values, True) == pytest.approx(
        np.sum(values.astype(np.float64) ** 2), rel=1e-6)
    assert residual_sum(driver, values, False) == pytest.approx(
        np.sum(np.abs(values.astype(np.float64))), rel=1e-6)


def test_residual_sum_precision(driver):
    # Accumulated or returned in float32, the small terms would be lost
    # next to the large one (float32 numbers near 1e8 are 8 apart)
    values = np.ones(1000)
    values[0] = 1e8
    assert residual_sum(driver, values, False) == 1e8 + 999


def test_residual_sum_is_the_same_bits_every_time(driver):
    # The threads add their sums up in a fixed order (an OpenMP
    # reduction adds them in the order the threads finish)
    values = np.random.default_rng(1).normal(size=10 ** 6)
    sums = {residual_sum(driver, values, True) for _ in range(30)}
    assert len(sums) == 1


def test_noise_sum(driver):
    # sum c^2 log(noise^2 / (scale_minimum error)^2), c the factor of
    # the residual: the weight of the item times those of the model and
    # of the data mask; none where the data are masked, and c^2 log(1 /
    # scale_minimum^2) where the model has no value
    memory = Memory(driver)
    inputs = _residual_inputs()
    masked = inputs['obs_m'] == 0
    missing = ~masked & (np.arange(1000) % 11 == 0)
    inputs['mdl_d'][missing] = np.nan
    total = memory.to_device(np.zeros(1, np.float64))
    driver.native_class('Objective', DTYPE)().noise_sum(
        **{k: memory.to_device(v) for k, v in inputs.items() if k != 'obs_d'},
        weight=0.7, scale=1.3, jitter=0.4, scale_minimum=0.5, sum=total)
    error = inputs['obs_e'].astype(float)
    c = 0.7 * inputs['mdl_w'] * inputs['obs_m']
    terms = c ** 2 * np.where(
        missing, np.log(1 / 0.5 ** 2),
        np.log(np.hypot(1.3 * error, 0.4) ** 2 / (0.5 * error) ** 2))
    assert memory.to_host(total)[0] == pytest.approx(
        np.sum(terms[~masked]), rel=1e-6)


# The edge of the tails of the density traits of the disks here, first
# in their constants (see _nodal.tail_edge)
EDGE = 1.0


def _trait_set(driver, memory, *traits_and_params, edge=None):
    """
    A native set of traits, each given with its parameter values, and
    the given edge first in their constants (of density traits).
    """
    traits_ = [trait for trait, _ in traits_and_params]
    first = [] if edge is None else [edge]
    consts = [first + [float(c) for c in trait.consts()] for trait in traits_]
    params = [list(params) for _, params in traits_and_params]
    return driver.native_class('TraitSet', DTYPE)(
        uids=memory.to_device(
            np.array([trait.uid() for trait in traits_], np.int32)),
        cvalues=memory.to_device(np.array(sum(consts, []), DTYPE)),
        ccounts=memory.to_device(
            np.array([len(c) for c in consts], np.int32)),
        pvalues=memory.to_device(np.array(sum(params, []), DTYPE)),
        pcounts=memory.to_device(
            np.array([len(p) for p in params], np.int32)))


def _directions(memory, *traits_):
    """The native directions of velocity polar traits."""
    return memory.to_device(
        np.array([trait.direction_uid() for trait in traits_], np.int32))


def evaluate_smdisk(driver, thick):
    """
    Evaluate a smooth disk with an exponential brightness profile, an
    arctan rotation curve, and a uniform velocity dispersion. A thick
    disk also has a sech2 vertical brightness profile.
    """
    memory = Memory(driver)
    spat_size = (49, 49, 21 if thick else 1)
    spec_size = 61
    image_shape = spat_size[1::-1]
    cube_shape = spat_size[::-1]
    outputs = dict(
        image=memory.to_device(np.zeros(image_shape, DTYPE)),
        scube=memory.to_device(np.zeros((spec_size,) + image_shape, DTYPE)),
        velocity=memory.to_device(np.zeros(cube_shape, DTYPE)),
        dispersion=memory.to_device(np.zeros(cube_shape, DTYPE)),
        weight=memory.to_device(np.zeros(cube_shape, DTYPE)))

    def scalar(value):
        return memory.to_device(np.array([value], DTYPE))

    def trait_set(trait, params=(), edge=None):
        return _trait_set(driver, memory, (trait, params), edge=edge)

    # A disk without height traits is evaluated as a thin disk
    heights = dict(
        # zmax far beyond the grid: the profile is not truncated
        rht=trait_set(traits.RHTraitSech2(zmax=100), (1.0,)),
        vht=trait_set(traits.VHTraitOne()),
        dht=trait_set(traits.DHTraitOne())) if thick else {}

    arctan = traits.VPTraitArctan('tan')
    disk = driver.native_class('Disk', DTYPE)(
        loose=False, tilted=False,
        rnodes=memory.to_device(np.linspace(0, 20, 21, dtype=DTYPE)),
        vsys=scalar(10), xpos=scalar(0.5), ypos=scalar(-1.0),
        posa=scalar(30), incl=scalar(50),
        rpt=trait_set(traits.RPTraitExponential(), (1.0, 5.0), EDGE),
        vpt=trait_set(arctan, (3.0, 200.0)),
        vpt_directions=_directions(memory, arctan),
        dpt=trait_set(traits.DPTraitUniform(), (25.0,)),
        **heights)
    # A thin disk is on the plane of the sky: no depth axis, of step 0
    grid = driver.native_class('Grid', DTYPE)(
        spat_size=spat_size,
        spat_step=(1.0, 1.0, 1.0 if thick else 0.0),
        spat_zero=(-24.0, -24.0, -(spat_size[2] // 2)),
        spat_rota=0,
        spec_size=spec_size, spec_step=10.0, spec_zero=-300.0)
    native_outputs = driver.native_class('Outputs', DTYPE)(
        lines=memory.to_device(np.array([[0, 1, 1]], DTYPE)),
        image=outputs['image'], scube=outputs['scube'],
        vdata_cmp=outputs['velocity'], ddata_cmp=outputs['dispersion'],
        vdweight_cmp=outputs['weight'])
    driver.native_class('Components', DTYPE).smooth_disk_evaluate(
        disk, grid, native_outputs)
    # The velocity and dispersion are weighted sums; their means are 0
    # where the disk is not
    result = {name: memory.to_host(array) for name, array in outputs.items()}
    weight = result.pop('weight')
    for name in ('velocity', 'dispersion'):
        result[name] = np.divide(
            result[name], weight, out=np.zeros_like(weight),
            where=weight != 0)
    return result


def test_smdisk_thin(driver, ndarrays_regression):
    check_against_reference(
        ndarrays_regression, 'smdisk_thin',
        evaluate_smdisk(driver, thick=False))


def test_smdisk_thick(driver, ndarrays_regression):
    check_against_reference(
        ndarrays_regression, 'smdisk_thick',
        evaluate_smdisk(driver, thick=True))


def disk_image(driver, rnodes=21, ntraits=1, heights=False, vpt=False,
               directions=True, vht=False, monte_carlo=False):
    """
    Evaluate into an image a native disk of rnodes radial nodes and
    ntraits uniform density traits (with uniform height traits, with
    heights), and optionally a velocity trait (with its direction, with
    directions, and its height trait, with vht), as a Monte Carlo disk
    with monte_carlo.
    """
    memory = Memory(driver)

    def scalar(value):
        return memory.to_device(np.array([value], DTYPE))

    def trait_set(trait, params, n, edge=None):
        first = [] if edge is None else [edge]
        consts = first + [float(c) for c in trait.consts()]
        return driver.native_class('TraitSet', DTYPE)(
            uids=memory.to_device(np.full(n, trait.uid(), np.int32)),
            cvalues=memory.to_device(np.array(consts * n, DTYPE)),
            ccounts=memory.to_device(np.full(n, len(consts), np.int32)),
            pvalues=memory.to_device(np.array(params * n, DTYPE)),
            pcounts=memory.to_device(np.full(n, len(params), np.int32)))
    options = dict(
        loose=False, tilted=False,
        rnodes=memory.to_device(np.linspace(0, 20, rnodes, dtype=DTYPE)),
        vsys=scalar(0), xpos=scalar(0), ypos=scalar(0),
        posa=scalar(0), incl=scalar(0),
        rpt=trait_set(traits.RPTraitUniform(), [1.0], ntraits, EDGE))
    if heights:
        options['rht'] = trait_set(
            traits.RHTraitUniform(zmax=10), [1.0], ntraits)
    if vpt:
        uniform = traits.VPTraitUniform('tan')
        options['vpt'] = trait_set(uniform, [100.0], 1)
        if directions:
            options['vpt_directions'] = _directions(memory, uniform)
    if vht:
        options['vht'] = trait_set(traits.VHTraitOne(), [], 1)
    disk = driver.native_class('Disk', DTYPE)(**options)
    image = memory.to_device(np.zeros((8, 8), DTYPE))
    grid = driver.native_class('Grid', DTYPE)(
        spat_size=(8, 8, 4 if heights else 1), spat_step=(1.0, 1.0, 1.0),
        spat_zero=(-4.0, -4.0, -2.0), spat_rota=0,
        spec_size=1, spec_step=1.0, spec_zero=0.0)
    outputs = driver.native_class('Outputs', DTYPE)(image=image)
    components = driver.native_class('Components', DTYPE)
    if monte_carlo:
        components.cloud_disk_evaluate(
            disk, grid, outputs,
            cloud_flux=memory.to_device(np.ones(1, DTYPE)),
            last_cloud_flux=memory.to_device(np.ones(1, DTYPE)), seed=0,
            quasi=False, linear=True, nclouds=10,
            ncloudscsum=memory.to_device(np.array([10], np.int32)),
            has_analytical_integral=memory.to_device(
                np.ones(ntraits, bool)),
            # (the words of the sums of the image, in float32: one each)
            sums=dict(image=memory.to_device(np.zeros((64, 1), np.uint64))),
            sums_bad=memory.to_device(np.zeros(1, np.int32)),
            light=10.0, line_flux=0.0)
    else:
        components.smooth_disk_evaluate(disk, grid, outputs)
    return memory.to_host(image)


@pytest.mark.parametrize('options, message', [
    # The kernels take at most MAX_TRAITS traits of a set
    (dict(ntraits=MAX_TRAITS + 1), f"at most {MAX_TRAITS} traits"),
    (dict(rnodes=1), "at least two radial nodes"),
    # A thick disk multiplies each polar trait by its height trait
    (dict(heights=True, vpt=True), "needs the height traits"),
    (dict(vpt=True, directions=False),
     "vpt_directions needs a direction for each velocity polar trait"),
    (dict(monte_carlo=True), "Monte Carlo disk needs density height")])
def test_disks_are_checked(driver, options, message):
    # The kernels trust the arrays of a disk: what they cannot handle is
    # an error, not a read out of bounds
    assert disk_image(driver).any()
    with pytest.raises(ValueError, match=message):
        disk_image(driver, **options)


def test_disk_traits_are_those_the_disk_kernels_evaluate(driver):
    # The image of a face-on thin disk is, at each pixel, the sum of its
    # density traits at the radius and azimuth of the pixel: the traits
    # evaluated apart are those of the kernels (the rings, the node-wise
    # values interpolated linearly, the tails beyond the last node, the
    # azimuth in degrees)
    memory = Memory(driver)
    rnodes = np.linspace(0, 20, 11)
    nodes = 1 + np.sin(rnodes / 3)
    disk = driver.native_class('Disk', DTYPE)(
        loose=False, tilted=False,
        rnodes=memory.to_device(rnodes.astype(DTYPE)),
        xpos=memory.to_device(np.array([0.5], DTYPE)),
        ypos=memory.to_device(np.array([-1.0], DTYPE)),
        posa=memory.to_device(np.array([0.0], DTYPE)),
        incl=memory.to_device(np.array([0.0], DTYPE)),
        rpt=_trait_set(
            driver, memory,
            (traits.RPTraitExponential(), (1.0, 6.0)),
            (traits.RPTraitNWUniform(), nodes),
            (traits.RPTraitNWHarmonic(2),
             np.concatenate((0.3 * nodes, np.full(11, 40.0)))),
            edge=EDGE))
    components = driver.native_class('Components', DTYPE)
    image = memory.to_device(np.zeros((48, 48), DTYPE))
    grid = driver.native_class('Grid', DTYPE)(
        spat_size=(48, 48, 1), spat_step=(1.0, 1.0, 1.0),
        spat_zero=(-24.0, -24.0, 0.0), spat_rota=0,
        spec_size=1, spec_step=1.0, spec_zero=0.0)
    components.smooth_disk_evaluate(
        disk, grid, driver.native_class('Outputs', DTYPE)(image=image))
    # At posa 0 and incl 0, the azimuth is atan2(-dx, dy)
    y, x = np.indices((48, 48)) - 24.0
    dx, dy = x - 0.5, y + 1.0
    r, theta = np.hypot(dx, dy), np.degrees(np.arctan2(-dx, dy))
    out = memory.to_device(np.zeros((3, r.size), DTYPE))
    components.disk_ptraits_evaluate(
        disk, 'rpt', memory.to_device(r.ravel().astype(DTYPE)),
        memory.to_device(theta.ravel().astype(DTYPE)), out)
    values = memory.to_host(out).reshape(3, 48, 48)
    # Beyond the last node too, with the tails of the traits
    np.testing.assert_allclose(
        values.sum(axis=0), memory.to_host(image), rtol=1e-5, atol=1e-5)


def thick_disk(driver, memory):
    """
    A thick native disk with an exponential density trait, a sech2
    height trait, and an arctan velocity trait.
    """
    def scalar(value):
        return memory.to_device(np.array([value], DTYPE))

    def trait_set(trait, params, edge=None):
        return _trait_set(driver, memory, (trait, params), edge=edge)

    arctan = traits.VPTraitArctan('tan')
    return driver.native_class('Disk', DTYPE)(
        loose=False, tilted=False,
        rnodes=memory.to_device(np.linspace(0, 20, 11, dtype=DTYPE)),
        vsys=scalar(0), xpos=scalar(0), ypos=scalar(0),
        posa=scalar(0), incl=scalar(0),
        rpt=trait_set(traits.RPTraitExponential(), (1, 5), EDGE),
        rht=trait_set(traits.RHTraitSech2(zmax=100), (1.5,)),
        vpt=trait_set(arctan, (3, 200)),
        vpt_directions=_directions(memory, arctan),
        vht=trait_set(traits.VHTraitOne(), ()))


def evaluate_disk_traits(
        driver, kind, r, other, polar=True, nrows=1, **options):
    """
    The values of the traits of one kind of thick_disk at the points of
    radii r and azimuths (polar traits) or heights (height traits)
    other, in an output of nrows rows.
    """
    memory = Memory(driver)
    components = driver.native_class('Components', DTYPE)
    function = components.disk_ptraits_evaluate if polar \
        else components.disk_htraits_evaluate
    out = memory.to_device(np.zeros((nrows, len(r)), DTYPE))
    function(
        thick_disk(driver, memory), kind,
        memory.to_device(np.array(r, DTYPE)),
        memory.to_device(np.array(other, DTYPE)), out, **options)
    return memory.to_host(out)


def test_disk_traits_of_each_kind(driver):
    # A velocity trait is projected on the line of sight: v cos(theta)
    # sin(incl), or without incl, its speed v; a density height trait is
    # a probability density of |z|
    r = np.array([1.0, 5.0, 12.0])
    speed = 200 * 2 / np.pi * np.arctan(r / 3)
    velocity = evaluate_disk_traits(driver, 'vpt', r, [60] * 3, incl=30)
    np.testing.assert_allclose(velocity[0], speed / 4, rtol=1e-6)
    velocity = evaluate_disk_traits(driver, 'vpt', r, [60] * 3)
    np.testing.assert_allclose(velocity[0], speed, rtol=1e-6)
    z = np.linspace(-20, 20, 4001)
    pdf = evaluate_disk_traits(
        driver, 'rht', np.full(z.size, 5.0), z, polar=False)[0]
    np.testing.assert_allclose(pdf, pdf[::-1])
    assert scipy.integrate.trapezoid(pdf, z) == pytest.approx(1, rel=1e-4)


@pytest.mark.parametrize('options, message', [
    (dict(kind='rht'), "kind must be one of 'rpt', 'vpt', 'dpt', 'zpt'"),
    (dict(kind='rpt', polar=False),
     "kind must be one of 'rht', 'vht', 'dht'"),
    (dict(kind='dpt'), "the disk has no traits of kind 'dpt'"),
    (dict(kind='rpt', incl=30), "incl is for the velocity traits"),
    (dict(kind='rpt', other=[60, 60]),
     "theta needs one value for each point"),
    (dict(kind='rpt', nrows=2), "out needs a row for each trait")])
def test_disk_traits_are_checked(driver, options, message):
    # The kernels trust their arguments: what they cannot evaluate is an
    # error, not a read out of bounds
    arguments = dict(r=[1, 5, 12], other=[60] * 3) | options
    with pytest.raises(ValueError, match=message):
        evaluate_disk_traits(driver, **arguments)


def test_opacity_accumulate(driver):
    # The optical depth of each voxel becomes that from the viewer
    # (before z = 0) to the far side of the voxel: a running sum along z
    memory = Memory(driver)
    transfer = driver.native_class('Transfer', DTYPE)()
    tau = smooth_cube((12, 5, 7))
    opacity = memory.to_device(tau)
    transfer.opacity_accumulate((7, 5, 12), opacity)
    np.testing.assert_array_equal(
        memory.to_host(opacity), np.cumsum(tau, axis=0, dtype=DTYPE))
    with pytest.raises(ValueError, match="wrong number of elements"):
        transfer.opacity_accumulate((7, 5, 11), opacity)
