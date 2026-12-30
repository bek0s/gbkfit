"""The samples of posteriors, which samplers write."""

import numpy as np

import gbkfit.outputs
from gbkfit_server.arrays import DoubleArrays
from gbkfit_server.describe.estimates import drawn_evenly


__all__ = [
    'Posterior',
    'read_posterior'
]


class Posterior(DoubleArrays):
    """
    The samples of the posterior of a fit. They are in the array
    'samples', of shape (elements, samples), and have equal weights.
    """
    names: tuple[str, ...]
    """The names of the free elements, in the order of the array."""
    nsamples: int
    """The number of samples."""


def read_posterior(
        run: gbkfit.outputs.Run, elements: tuple[str, ...]
) -> tuple[Posterior, np.ndarray]:
    """
    Return the samples of the posterior of a run.

    The samples of a nested sampler have weights. The same number of
    samples is then drawn from them by weight, so that the samples
    returned have equal weights (see drawn_evenly).

    Parameters
    ----------
    run : Run
        The run, which has a posterior.
    elements : tuple of str
        The names of the free elements. An element without samples is
        left out.
    """
    table = run.read(run.product('posterior'))
    names = tuple(name for name in elements if name in table.colnames)
    count = len(table)
    samples = np.empty((len(names), count))
    for row, name in zip(samples, names, strict=True):
        row[:] = table[name]
    if 'weight' in table.colnames and count > 0:
        samples = samples[:, drawn_evenly(table, count)]
    return Posterior(names=names, nsamples=count), samples
