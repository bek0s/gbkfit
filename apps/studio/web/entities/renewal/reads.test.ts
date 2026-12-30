import { expect, test } from 'vitest';
import { evaluationQuery, viewQuery, type Subject } from '@/entities/evaluation/queries';
import type { PieceFolder } from '@/entities/project/projectIndex';
import { draftQuery } from '@/shared/api/drafts';
import { DATA, isMadeOf } from './reads';

const MODELS: Subject[] = [
  { kind: 'setup', project: 'study', setup: 'fit', observation_index: 0, part: null },
  { kind: 'galaxy', project: 'study', content: {}, values: {}, view: 'sky', size: 64 },
  {
    kind: 'galaxy-through',
    project: 'study',
    content: {},
    values: {},
    observation: 'cube',
    shift: [0, 0],
    with_mock: false,
  },
  { kind: 'run', run_id: 'study/runs/fit/1', observation_index: 0, part: null },
] as Subject[];

const madeOf = (folder: PieceFolder | typeof DATA, project = 'study') =>
  MODELS.filter((of) => isMadeOf(evaluationQuery(of).queryKey, project, new Set([folder]))).map(
    ({ kind }) => kind,
  );

test('a model is made of the pieces that it names, and a run of none', () => {
  expect(madeOf('psfs')).toEqual(['setup', 'galaxy-through']);
  expect(madeOf('galaxies')).toEqual(['setup']);
  expect(madeOf('setups')).toEqual([]);
  expect(madeOf('psfs', 'other')).toEqual([]);
  expect(madeOf(DATA)).toEqual(['setup', 'galaxy', 'galaxy-through']);
});

test('what is worked out of a draft is made of the pieces that it names', () => {
  const draft = { project: 'study', content: {} };
  const galaxy = draftQuery('/descriptions/galaxy', draft).queryKey;
  const observation = draftQuery('/descriptions/observation', draft).queryKey;
  expect(isMadeOf(galaxy, 'study', new Set(['setups']))).toBe(true);
  expect(isMadeOf(galaxy, 'study', new Set(['psfs']))).toBe(false);
  expect(isMadeOf(observation, 'study', new Set(['fitters', 'psfs']))).toBe(true);
  expect(isMadeOf(observation, 'other', new Set(['psfs', DATA]))).toBe(false);
});

test('a view is of a model, not of what this names', () => {
  const view = { view: 'planes', item: null, kinds: ['model'], channel: 0 } as const;
  const model = { of: MODELS[0], revision: 'a' };
  const { queryKey } = viewQuery<'planes'>(model, { ...view, kinds: ['model'] });
  expect(isMadeOf(queryKey, 'study', new Set(['psfs', DATA]))).toBe(false);
});
