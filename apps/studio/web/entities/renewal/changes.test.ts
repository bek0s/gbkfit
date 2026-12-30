import { expect, test } from 'vitest';
import type { PieceSummary, Project } from '@/shared/api/contract';
import { changesOf } from './changes';

const piece = (folder: PieceSummary['folder'], name: string, modified: string): PieceSummary => ({
  folder,
  name,
  file: `study/${folder}/${name}.yaml`,
  type: null,
  modified,
});

const project = (pieces: PieceSummary[]): Project => ({
  path: 'study',
  name: 'study',
  problem: null,
  revision: '',
  data_revision: '',
  is_older: false,
  has_notes: false,
  pieces,
  links: [],
  pairs: [],
});

const names = (pieces: { folder: string; name: string }[]) =>
  pieces.map(({ folder, name }) => `${folder}/${name}`);

test('what was written, made, renamed and deleted since is told apart', () => {
  const before = project([
    piece('galaxies', 'disk', '1'),
    piece('galaxies', 'gas', '1'),
    piece('params', 'disk', '1'),
    piece('setups', 'fit', '1'),
  ]);
  // The values of disk have changed, gas was deleted, and fit has a new name
  const now = project([
    piece('galaxies', 'disk', '1'),
    piece('params', 'disk', '2'),
    piece('psfs', 'beam', '2'),
    piece('setups', 'best', '1'),
  ]);
  const { written, gone } = changesOf(before, now);
  expect(names(written)).toEqual(['params/disk', 'psfs/beam', 'setups/best']);
  expect(names(gone)).toEqual(['galaxies/gas', 'setups/fit']);
  expect(changesOf(now, now)).toEqual({ written: [], gone: [] });
});
