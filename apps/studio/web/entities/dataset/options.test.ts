import { describe, expect, it } from 'vitest';
import { EMPTY_ITEM } from './item';
import { datasetOptions, savedAgain } from './options';
import { NO_EDITS } from './prepEdits';
import { NO_SPECTRAL } from './spectralAxis';
import { array, KIND, resolvedDraft } from './testDraft';

it('a mask marks what its header states, unless the user says', () => {
  // In files of MaNGA a mask is not 0 where the values are bad
  const files = {
    'p/data/map.fits': [
      array(0, 'FLUX', [40, 30]),
      { ...array(1, 'MASK', [40, 30]), mask_kind: 'invalid' as const },
    ],
  };
  const chosen = {
    data: { file: 'p/data/map.fits', array: 'FLUX' },
    mask: { file: 'p/data/map.fits', array: 'MASK' },
  };
  const options = (maskKind: 'valid' | null) => {
    const items = { [KIND.image.first[0]]: { ...EMPTY_ITEM, files: chosen, maskKind } };
    return datasetOptions(
      resolvedDraft('image', { items, spectral: NO_SPECTRAL, edits: NO_EDITS }, files),
      'p',
    );
  };
  expect(options(null)).toMatchObject({ mask_kind: 'invalid' });
  expect(options('valid')).not.toHaveProperty('mask_kind');
});

describe('a dataset saved again', () => {
  it('keeps the options saved that its draft does not hold', () => {
    const saved = {
      type: 'pixel_spectra',
      data: 'a.fits',
      mask: 'm.fits',
      beam: { bmaj: 3 },
      rpix: [1, 2],
      spectral: { rest: '1 GHz', frame: 'lsrk', rpix: 4 },
    };
    const options = { type: 'pixel_spectra', data: 'b.fits', spectral: { convention: 'radio' } };
    expect(savedAgain(KIND.cube, saved, options, false)).toEqual({
      ...options,
      beam: { bmaj: 3 },
      rpix: [1, 2],
      spectral: { convention: 'radio', frame: 'lsrk', rpix: 4 },
    });
    // A crop moves the reference pixels, so they are not kept for files from a preparation
    expect(savedAgain(KIND.cube, saved, options, true)).toEqual({
      ...options,
      beam: { bmaj: 3 },
      spectral: { convention: 'radio', frame: 'lsrk' },
    });
  });

  it('keeps the options of each moment map saved', () => {
    const saved = {
      type: 'pixel_moments',
      moment0: { data: 'a.fits', beam: { bmaj: 3 } },
      moment1: { data: 'v.fits' },
      rota: 10,
    };
    const options = { type: 'pixel_moments', moment0: { data: 'b.fits' } };
    expect(savedAgain(KIND.moments, saved, options, false)).toEqual({
      type: 'pixel_moments',
      moment0: { data: 'b.fits', beam: { bmaj: 3 } },
      rota: 10,
    });
  });
});
