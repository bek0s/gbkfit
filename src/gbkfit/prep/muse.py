"""
The tables of the PSF and the LSF of MUSE, of their varying widths
along the spectral axis.
"""

import astropy.io.fits as fits
import astropy.table
import astropy.units as u
import numpy as np


__all__ = [
    'muse_lsf_table',
    'muse_psf_table'
]


# The wavelengths (Angstrom) of the tables of MUSE (its range, and more)
_MUSE_WAVELENGTHS = np.arange(4600.0, 9401.0, 50.0)

# The names of the modes of the PSFs of MUSE (FSFMODE) that MPDAF writes
# as numbers
_MODE_NAMES = {
    2: 'MOFFAT2',
    '2': 'MOFFAT2'
}


def muse_psf_table(header: fits.Header) -> astropy.table.QTable:
    """
    Return the PSF of a MUSE cube (from the keywords of its header: the
    modes MOFFAT1 and 2 of MPDAF, its first field) as a table of the
    options fwhm and beta of a Moffat PSF against wavelength
    (see PSFMoffat.from_fwhm). MOFFAT1 is the PSF of Bacon et al. 2017:
    a constant beta and a FWHM linear in wavelength; MOFFAT2 has
    polynomials of the wavelength for both.

    Parameters
    ----------
    header : Header
        The header of the cube.

    Returns
    -------
    QTable
        The PSF.

    Raises
    ------
    ValueError
        If the header has no PSF of MUSE, or lacks keywords of it.

    References
    ----------
    Bacon, R., et al. 2017, A&A, 608, A1
    Piqueras, L., et al. 2019, ASP Conf. Ser., 521, 545 (MPDAF)
    """
    wavelengths = _MUSE_WAVELENGTHS
    mode = header.get('FSFMODE')
    mode = _MODE_NAMES.get(mode, mode)
    if mode not in ('MOFFAT1', 'MOFFAT2'):
        raise ValueError(
            f"the header has no PSF of MUSE: FSFMODE must be MOFFAT1 or "
            f"MOFFAT2; it is {header.get('FSFMODE')!r}")
    fields = [f for f in (*range(10), 99) if f'FSF{f:02d}BET' in header
              or f'FSF{f:02d}FNC' in header]
    if not fields:
        raise ValueError(
            f"the header has FSFMODE {mode}, but no field of it "
            f"(FSF00BET or FSF00FNC, ...)")
    key = f'FSF{fields[0]:02d}'
    try:
        if mode == 'MOFFAT1':
            fwhm = header[f'{key}FWA'] + header[f'{key}FWB'] * wavelengths
            beta = np.full_like(wavelengths, header[f'{key}BET'])
        else:
            # Polynomials of the wavelength normalised to [-0.5, 0.5]
            # in the range FSFLB1 to FSFLB2, the coefficient of the
            # highest power first
            lb1, lb2 = header['FSFLB1'], header['FSFLB2']
            x = (wavelengths - lb1) / (lb2 - lb1) - 0.5
            fwhm = np.polyval([
                header[f'{key}F{k:02d}']
                for k in range(header[f'{key}FNC'])], x)
            beta = np.polyval([
                header[f'{key}B{k:02d}']
                for k in range(header[f'{key}BNC'])], x)
    except KeyError as e:
        raise ValueError(
            f"the PSF of MUSE ({mode}) of the header is incomplete: "
            f"{e.args[0]}") from None
    return astropy.table.QTable(dict(
        wavelength=wavelengths * u.Angstrom, fwhm=fwhm * u.arcsec,
        beta=beta * u.dimensionless_unscaled))


def muse_lsf_table() -> astropy.table.QTable:
    """
    Return the LSF of MUSE as a table of its FWHM against wavelength: a
    Gaussian (an approximation; the LSF of MUSE is not quite one) of the
    FWHM of the UDF-10 field (Bacon et al. 2017, eq. 8), of w the
    wavelength in Angstrom:

        fwhm = 5.866e-8 w^2 - 9.187e-4 w + 6.040 Angstrom

    Returns
    -------
    QTable
        The table: the wavelength and the FWHM (Angstrom).

    References
    ----------
    Bacon, R., et al. 2017, A&A, 608, A1
    """
    w = _MUSE_WAVELENGTHS
    fwhm = 5.866e-8 * w ** 2 - 9.187e-4 * w + 6.040
    return astropy.table.QTable(dict(
        wavelength=w * u.Angstrom, fwhm=fwhm * u.Angstrom))
