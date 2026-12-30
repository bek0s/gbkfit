"""
Regenerate the reference model outputs stored in this directory.

The references were produced with commit 6f79336 (the last version of
gbkfit that evaluated models end to end before the 2025 refactor, plus
two small NumPy 2 fixes), from these configurations in the config format
of that version. The configurations have since been converted to the
current format. The references are used by
tests/evaluation/test_reference_models.py to check that the current code
still produces the same models.

Since then, the spectral lines are integrated over each channel instead
of sampled at its centre, so the references were made again with the
current code. Before that, the outputs were checked to differ from those
of 6f79336 by that change only: the same flux in each spaxel (to 2e-5),
and lines whose variance is larger by that of a channel (step^2 / 12).

They were made again when the Gaussian cdf that integrates the lines
was computed in float instead of double (2026-10-10). The cubes changed
by at most 2e-7 of their peak, but the moments 1 and 2 of faint spaxels,
ratios of small sums, by more than the tolerance of the tests: up to
2e-4 km/s where moment 0 is above 10% of its peak, 1.4e-3 km/s above 1%,
and more at the noise of the convolutions, where one spaxel at the
cutoff of moment 0 became masked.

They were made again (2026-10-15) with float64 FFTs, the default since,
and the lines integrated over the channels from the masses of their
tails (exact far in their wings). The float32 FFTs had left noise in
the moments where moment 0 is above 1% of its peak: up to 2.6e-3 km/s
in moment 2 against a float64 model (now 2.2e-5), reshuffled by any
change of the model's values.

They were made again (2026-10-31) when disks stopped ending at their
last ring: beyond it, their density goes on as its tail
(see traits.RPTrait.tail_scale), and their other node-wise values keep
those of the last ring. Within the last ring the disks are the same (the
kernels were checked to change only beyond it); the PSF spreads the
light of the tails into the pixels near the last ring.

They were made again (2026-11-07) when thick smooth disks took the mean
of their height profiles over the heights that each voxel spans along
the line of sight, instead of their value at its centre (so that a layer
thinner than a voxel keeps its light, see rh_trait_mean). The thick disk
changed by at most 9.7e-4 of its peak; the thin ones not at all.

The thick one was made again (2026-12-25) when the voxels of thick
smooth disks took the exact light of their height profiles along the
line of sight, with their other traits and their kinematics at its
centroid (see gmodel_smdisk_evaluate_piece). It changed by at most
1.9e-3 of its peak. Against the same disk at a 16 times finer depth
step, its error is the same as before (the root mean square 5.4e-5 of
the peak, 5.3e-5 before, at most 9.4e-4 with the PSF, 9.7e-4 before),
and its total flux is closer (4.8e-6, 1.0e-5 before).

The thin ones were made again (2026-12-31) when the pixels around the
narrow peaks of smooth components took their means (see peaks.py of
gbkfit.model.components): here those around the centre of the disk, by
at most 1.8e-2 of the peak of the cube and 8.5e-3 of that of moment 0.

Usage:

    python make_references.py PYTHON

where PYTHON is the interpreter of an environment with the version of
gbkfit that makes the references (now the current code). Every
<case>.yaml in this directory is evaluated by the eval task in mode
model, and its FITS outputs are stored in <case>.npz, keyed by the file
names of older versions: model_0_<item>_<d, m or w> (the model, its mask
and its weights).
"""

import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
from astropy.io import fits


HERE = pathlib.Path(__file__).parent

# The kinds of the products of the model, by their parts in the file
# names of older versions
PARTS = dict(model='d', model_mask='m', model_weight='w')


def eval_command(python, config):
    """
    Return the arguments of `python -m` that evaluate the model of a
    configuration into output/, by the version of gbkfit of an
    interpreter: its task runner, or the command-line tool of older
    versions.
    """
    older = subprocess.run(
        [python, '-c', 'import gbkfit.apps.cli'], capture_output=True)
    if older.returncode == 0:
        return ['gbkfit.apps.cli', 'eval', 'model', str(config)]
    options = dict(
        mode='model', config=str(config), profile_iters=0,
        output_dir='output', if_exists='fail')
    return ['gbkfit.tasks', 'eval', json.dumps(options)]


def evaluate_model(python, config, workdir):
    """Evaluate a model configuration and return its FITS outputs."""
    subprocess.run(
        [python, '-m', *eval_command(python, config)],
        cwd=workdir, check=True, capture_output=True)
    manifest = workdir / 'output' / 'gbkfit.json'
    if manifest.exists():
        # Newer versions write a run, whose manifest lists its
        # products
        return {
            f"model_0_{p['ids']['item']}_{PARTS[p['kind']]}":
                fits.getdata(workdir / 'output' / p['path'])
            for p in json.loads(manifest.read_text())['products']
            if p['kind'] in PARTS}
    # Older versions write their outputs to the working directory, newer
    # ones to an output directory, so search both
    return {
        path.stem: fits.getdata(path)
        for path in sorted(workdir.rglob('model_[0-9]*.fits'))}


def main():
    python = sys.argv[1]
    for config in sorted(HERE.glob('*.yaml')):
        with tempfile.TemporaryDirectory() as workdir:
            outputs = evaluate_model(python, config, pathlib.Path(workdir))
        np.savez_compressed(config.with_suffix('.npz'), **outputs)
        print(f"{config.name}: {', '.join(outputs)}")


if __name__ == '__main__':
    main()
