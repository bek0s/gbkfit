"""The samples of the posteriors that the samplers leave."""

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
    The samples of the free elements of a fit, all of equal weights: the
    array 'samples', (elements, samples).
    """
    names: tuple[str, ...]
    """The elements, by name."""
    nsamples: int


def read_posterior(
        run: gbkfit.outputs.Run, elements: tuple[str, ...]
) -> tuple[Posterior, np.ndarray]:
    """
    Read the samples of a run that has some, of those of these elements
    that they are of. Those of a nested sampler have weights: as many
    samples are drawn of them by these (see drawn_evenly).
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
