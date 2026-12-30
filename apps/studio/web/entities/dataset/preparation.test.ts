import { describe, expect, it } from 'vitest';
import type { DatasetDraft } from './draft';
import { EMPTY_ITEM } from './item';
import type { DatasetKind } from './kinds';
import { draftOfPreparation, errorsMadeFrom, preparedOptions, prepRequest } from './preparation';
import { NO_EDITS } from './prepEdits';
import type { Resolved } from './resolved';
import { NO_SPECTRAL } from './spectralAxis';
import { array, KIND, resolvedDraft } from './testDraft';

describe('a draft prepared and edited again', () => {
  it('gives back the files and the edits of a cube', () => {
    // The errors are variances according to their header, as in files of MUSE
    const files = {
      'p/data/cube.fits': [
        array(0, 'PRIMARY', [40, 30, 20]),
        { ...array(1, 'STAT', [40, 30, 20]), error_kind: 'variance' as const },
      ],
    };
    const draft: DatasetDraft = {
      items: {
        cube: {
          files: {
            data: { file: 'p/data/cube.fits' },
            error: { file: 'p/data/cube.fits', array: 'STAT' },
          },
          errorValue: null,
          errorKind: null,
          maskKind: 'valid',
          unit: '',
        },
      },
      spectral: {
        kind: null,
        convention: 'radio',
        line: '',
        unit: '',
        redshift: '',
        axisUnit: '',
        medium: 'air',
      },
      edits: {
        ...NO_EDITS,
        x: ['2', '30'],
        channels: ['5', '14'],
        values: { cube: { below: '0.001', above: '', sigma: '' } },
        regions: '1',
        minify: true,
      },
    };
    const request = prepRequest(resolvedDraft('cube', draft, files));
    expect(request.options).toMatchObject({
      roi_spat: [2, 31, 0, 30],
      roi_spec: [5, 15],
      clip_min: 0.001,
      error_kind: 'variance',
      spectral: { convention: 'radio', medium: 'air' },
    });
    const [data, error] = ['p/data/prep_cube.fits', 'p/data/prep_cube_error.fits'];
    const made = [{ data, error, mask: null, footprint: null }];
    const dataset = preparedOptions(resolvedDraft('cube', draft, files), made, 'p');
    const again = draftOfPreparation(
      KIND.cube,
      dataset,
      { ...request, files: made, time: '' },
      'p',
    );
    expect(again.items.cube.files).toEqual({
      data: { file: 'p/data/cube.fits', array: 'PRIMARY' },
      error: { file: 'p/data/cube.fits', array: 'STAT' },
    });
    expect(again.items.cube.errorKind).toBe('variance');
    expect(again.spectral).toEqual(draft.spectral);
    expect(again.edits).toEqual({ ...draft.edits, y: ['0', '29'] });
    expect(again.spectral.convention).toBe('radio');
  });

  it('finds each moment map in the lists of prep', () => {
    const map = (name: string) => [array(0, name, [10, 8])];
    const files = { 'data/m0.fits': map('M0'), 'data/m1.fits': map('M1') };
    const draft: DatasetDraft = {
      items: {
        moment0: { ...EMPTY_ITEM, files: { data: { file: 'data/m0.fits' } } },
        moment1: { ...EMPTY_ITEM, files: { data: { file: 'data/m1.fits' } } },
      },
      spectral: NO_SPECTRAL,
      edits: { ...NO_EDITS, values: { moment1: { below: '', above: '300', sigma: '' } } },
    };
    const request = prepRequest(resolvedDraft('moments', draft, files));
    expect(request.options).toMatchObject({
      file_d: ['data/m0.fits', 'data/m1.fits'],
      clip_max: [null, 300],
      clip_min: null,
    });
    const made = ['data/prep_m0.fits', 'data/prep_m1.fits'].map((data) => ({
      data,
      error: null,
      mask: null,
      footprint: null,
    }));
    const dataset = preparedOptions(resolvedDraft('moments', draft, files), made, '.');
    expect(dataset).toEqual({
      type: 'pixel_moments',
      moment0: { data: 'data/prep_m0.fits' },
      moment1: { data: 'data/prep_m1.fits' },
    });
    const again = draftOfPreparation(
      KIND.moments,
      dataset,
      { ...request, files: made, time: '' },
      '.',
    );
    expect(again.items.moment1.files.data?.file).toBe('data/m1.fits');
    expect(again.edits.values.moment1.above).toBe('300');
  });
});

describe('the errors that prep makes', () => {
  const slots = [{ key: 'cube' }] as Resolved['slots'];
  const of = (
    edits: Partial<typeof NO_EDITS>,
    item: Partial<typeof EMPTY_ITEM> = {},
    kind: DatasetKind = 'cube',
  ) =>
    errorsMadeFrom({
      kind,
      slots,
      draft: {
        items: { cube: { ...EMPTY_ITEM, ...item } },
        spectral: NO_SPECTRAL,
        edits: { ...NO_EDITS, ...edits },
      },
    });
  it('are of the noise of each channel, or of the noise added', () => {
    expect(of({})).toBeNull();
    expect(of({ noise: true })).toBe('noise');
    expect(of({ noise: true, added: '0.1' })).toBe('added');
    expect(of({ noise: true }, {}, 'image')).toBeNull();
    expect(of({ added: '0.1' }, {}, 'image')).toBe('added');
  });
  it('are none of data with errors', () => {
    expect(of({ noise: true }, { errorValue: '0.002' })).toBeNull();
    expect(of({ noise: true }, { files: { error: { file: 'e.fits' } as never } })).toBeNull();
  });
});
