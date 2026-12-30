// Drafts for tests, with descriptions of their files, without a server.
import type { DataArray } from '@/shared/api/contract';
import { usedSlots, type DatasetDraft } from './draft';
import { kindInfo, type DatasetKind } from './kinds';
import { arraysOf, NO_FOOTPRINT, type Resolved } from './resolved';

// An array as the server describes it. `shape` is the number of pixels along x and y, and of
// channels. The axes only have their types.
export function array(
  index: number,
  name: string,
  shape: number[],
  axes = ['RA---TAN', 'DEC--TAN', 'VRAD'],
): DataArray {
  return {
    index,
    name,
    shape: shape.toReversed(),
    axes: axes
      .slice(0, shape.length)
      .map((ctype) => ({ ctype, cunit: '' }))
      .toReversed(),
    unit: 'Jy/beam',
    pixel_scale: null,
    sky: null,
    beam: null,
    channel_beams: [],
    rms: null,
    error_kind: null,
    mask_kind: null,
    is_velocity_ambiguous: false,
    spectral: null,
    velocities: null,
    header_range: null,
    problems: [],
    planes: [],
  };
}

// A short version of the library's schema of datasets. It has a dataset of moments with three maps,
// and an option of the grid.
const DATA_FILES = {
  anyOf: [
    { type: 'object', properties: { data: {}, unit: {} }, required: ['data'] },
    { type: 'null' },
  ],
};
const DEFS = {
  dataset: {
    oneOf: [
      {
        type: 'object',
        properties: {
          type: { const: 'pixel_moments' },
          moment0: { ...DATA_FILES, title: 'Moment 0' },
          moment1: { ...DATA_FILES, title: 'Moment 1' },
          h3: { ...DATA_FILES, title: 'Gauss-Hermite h3' },
          rota: { type: 'number' },
        },
      },
    ],
  },
};
export const KIND = {
  cube: kindInfo('cube', DEFS),
  image: kindInfo('image', DEFS),
  moments: kindInfo('moments', DEFS),
};

// The descriptions of files, as useDataFiles gives them. The files in `stale` have descriptions for
// old options.
export const known =
  (files: Record<string, DataArray[]>, stale: string[] = []) =>
  (file: string) => ({
    file: files[file] && { file, arrays: files[file], preparation: null },
    current: !stale.includes(file),
  });

// A draft with the descriptions of its files
export function resolvedDraft(
  kind: DatasetKind,
  draft: DatasetDraft,
  files: Record<string, DataArray[]>,
  stale: string[] = [],
): Resolved {
  const ndim = kind === 'cube' ? 3 : 2;
  const reading = { spectral: {} };
  return {
    kind,
    slots: usedSlots(KIND[kind], draft),
    draft,
    arrays: Object.fromEntries(
      Object.entries(draft.items).map(([key, item]) => [
        key,
        arraysOf(item, known(files, stale), ndim),
      ]),
    ),
    footprint: NO_FOOTPRINT,
    reading,
  };
}
