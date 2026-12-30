import { expect, test } from 'vitest';
import type { PieceSummary, Project } from '@/shared/api/contract';
import { indexOf, takenNames } from './projectIndex';

const piece = (folder: PieceSummary['folder'], name: string): PieceSummary => ({
  folder,
  name,
  file: `study/${folder}/${name}.yaml`,
  type: null,
  modified: '2026-12-29T00:00:00Z',
});

const project: Project = {
  path: 'study',
  name: 'study',
  problem: null,
  revision: 'a',
  data_revision: '',
  is_older: false,
  has_notes: false,
  pieces: [piece('galaxies', '10'), piece('galaxies', '9'), piece('params', '9')],
  links: [],
  pairs: [],
};

test('the pieces of a project are found by their folder and name', () => {
  const index = indexOf(project);
  // The names are in the order of the server, even if they look like numbers
  expect(index.names.galaxies).toEqual(['10', '9']);
  expect(index.names.setups).toEqual([]);
  expect(index.pieceOf('params', '9')?.file).toBe('study/params/9.yaml');
  expect(index.pieceOf('params', '10')).toBeUndefined();
  expect(index.revision).toBe('a');
  expect(takenNames(index, 'galaxies')).toEqual(['10', '9', '9']);
  expect(takenNames(index, 'psfs')).toEqual([]);
});
