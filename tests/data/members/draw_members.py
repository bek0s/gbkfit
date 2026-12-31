"""
Draw the models of the member cases (see make_members.py) on one page,
to look at: each member of each family of the catalogue, its light and,
if it is a cube, the mean velocity and the width of its line. The tests
say that a model is still the same; only a look says that it is what it
should be (e.g. a new member, before its reference values are written).

Usage:

    python draw_members.py [--output FILE] [--driver NAME] [FAMILY ...]

All families by default, to members.png. The light and the width go from
0 to their largest, and the velocity from approaching (blue) to receding
(red); both only where the light is brighter than 1% of its peak.
"""

import argparse
import itertools

import make_members
import matplotlib.pyplot as plt
import numpy as np


# The cases on each row of the page, and the size of a map (inches)
CASES_PER_ROW = 5
MAP_SIZE = 1.2


def maps(case: make_members.Case, driver: str) -> list[np.ndarray]:
    """
    Return the maps to draw of the first observation of a case: its
    light and, if it is a cube, the mean velocity and the width (rms) of
    its line, in channels from the middle one.
    """
    (item,) = make_members.models(case, driver)[0].values()
    data = np.asarray(item.data, dtype=float)
    if data.ndim == 2:
        return [data]
    light = data.sum(axis=0)
    bright = light > 0.01 * light.max()
    line = data / np.where(bright, light, np.nan)
    channels = np.arange(len(data)) - (len(data) - 1) / 2
    velocity = np.tensordot(channels, line, 1)
    variance = np.tensordot(channels ** 2, line, 1) - velocity ** 2
    return [light, velocity, np.sqrt(np.maximum(variance, 0))]


def draw(families: list[str], driver: str, output: str) -> None:
    """
    Draw the cases of the families, each family on rows of its own.
    """
    cases = [case for case in make_members.cases().values()
             if case.family in families]
    rows = []
    for _, family in itertools.groupby(cases, key=lambda case: case.family):
        rows += itertools.batched(family, CASES_PER_ROW)
    figure, axes = plt.subplots(
        len(rows), 3 * CASES_PER_ROW, squeeze=False, layout='constrained',
        figsize=(3 * CASES_PER_ROW * MAP_SIZE, len(rows) * MAP_SIZE * 1.2))
    for ax in axes.flat:
        ax.set_axis_off()
    for row, row_axes in zip(rows, axes):
        for case, case_axes in zip(row, itertools.batched(row_axes, 3)):
            case_axes[0].set_title(case.name, fontsize=6, loc='left')
            light, *line = maps(case, driver)
            case_axes[0].imshow(light, origin='lower', cmap='magma', vmin=0)
            if line:
                velocity, width = line
                # At least 0.1 channels, or rounding looks like rotation
                largest = np.nanmax(np.abs(velocity), initial=0.1)
                case_axes[1].imshow(
                    velocity, origin='lower', cmap='coolwarm', vmin=-largest,
                    vmax=largest)
                case_axes[2].imshow(
                    width, origin='lower', cmap='viridis', vmin=0)
    figure.savefig(output, dpi=100)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('families', nargs='*')
    parser.add_argument('--driver', default='host')
    parser.add_argument('--output', default='members.png')
    args = parser.parse_args()
    draw(args.families or list(make_members.SLOTS), args.driver, args.output)
    print(args.output)


if __name__ == '__main__':
    main()
