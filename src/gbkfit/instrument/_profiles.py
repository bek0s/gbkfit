"""
The profiles of the analytic PSFs and LSFs: their 1d forms, of peak 1
at 0, and their scales of a full width at half maximum (except the
Gaussian's, which is astropy.stats.gaussian_fwhm_to_sigma).
"""

import astropy.units as u
import numpy as np


def ggauss_fwhm_to_alpha[T: (float, u.Quantity)](fwhm: T, beta: float) -> T:
    """
    Return the scale alpha of a generalised Gaussian
    exp(-(|x| / alpha)^beta) of the given full width at half maximum.
    """
    return fwhm / (2 * np.log(2) ** (1 / beta))


def moffat_fwhm_to_alpha[T: (float, u.Quantity)](fwhm: T, beta: float) -> T:
    """
    Return the scale alpha of a Moffat (1 + (x / alpha)^2)^(-beta) of
    the given full width at half maximum.
    """
    return fwhm / (2 * np.sqrt(2 ** (1 / beta) - 1))


def gauss(x: np.ndarray, sigma: float) -> np.ndarray:
    """
    Return a Gaussian of standard deviation sigma at each value of x:
    exp(-x^2 / (2 sigma^2)).
    """
    return np.exp(-x * x / (2 * sigma * sigma))


def ggauss(x: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """
    Return a generalised Gaussian of scale alpha and shape beta at each
    value of x: exp(-(|x| / alpha)^beta).
    """
    return np.exp(-np.power(np.abs(x) / alpha, beta))


def lorentz(x: np.ndarray, gamma: float) -> np.ndarray:
    """
    Return a Lorentzian of half width at half maximum gamma at each
    value of x: gamma^2 / (x^2 + gamma^2).
    """
    return gamma * gamma / (x * x + gamma * gamma)


def moffat(x: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """
    Return a Moffat of scale alpha and power beta at each value of x:
    (1 + (x / alpha)^2)^(-beta).
    """
    return np.power(1 + np.power(x / alpha, 2), -beta)
