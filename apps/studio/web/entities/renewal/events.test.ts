import { QueryClient } from '@tanstack/react-query';
import { expect, test, vi } from 'vitest';
import { evaluationQuery, type Subject } from '@/entities/evaluation/queries';
import { pieceKey } from '@/entities/piece/queries';
import { notesKey, projectKey, projectsKey } from '@/entities/project/queries';
import { runsQuery } from '@/entities/run/queries';
import type { AnyRun, ProjectChanged } from '@/shared/api/contract';
import { renewAll, renewBy } from './events';

vi.mock('@/shared/api/client', () => ({ call: vi.fn() }));

const modelOf = (run: string): Subject => ({
  kind: 'run',
  run_id: run,
  observation_index: 0,
  part: null,
});
const [first, second] = ['study/runs/disk/1', 'study/runs/disk/2'];

const isOld = (client: QueryClient, queryKey: readonly unknown[]) =>
  client.getQueryState(queryKey)?.isInvalidated;

const written = (changes: Partial<ProjectChanged>): ProjectChanged => ({
  type: 'project',
  project: 'study',
  revision: 'b',
  moved_from: null,
  renamed: null,
  order: 1,
  ...changes,
});

test('what is made of the best fit of a run is old once it ends, not as it goes', () => {
  const client = new QueryClient();
  const keys = [first, second].map((run) => evaluationQuery(modelOf(run)).queryKey);
  const since = ['recipe-changes', 'study', 'disk', first, ''];
  for (const key of [...keys, since]) client.setQueryData<object>(key, {});
  const run = { id: first, project: 'study', setup: 'disk', number: 1, order: 2 };
  renewBy(client, { type: 'run', run: { ...run, state: 'running' } as AnyRun });
  expect([...keys, since].map((key) => isOld(client, key))).toEqual([false, false, false]);
  renewBy(client, { type: 'run', run: { ...run, state: 'complete' } as AnyRun });
  expect([...keys, since].map((key) => isOld(client, key))).toEqual([true, false, true]);
});

test('what was read of a run that is deleted is forgotten', () => {
  const client = new QueryClient();
  const keys = [first, second].map((run) => evaluationQuery(modelOf(run)).queryKey);
  for (const key of keys) client.setQueryData<object>(key, {});
  renewBy(client, { type: 'run-deleted', project: 'study', run_id: first, order: 2 });
  expect(keys.map((key) => client.getQueryData(key) !== undefined)).toEqual([false, true]);
});

test('an index is old by a write of another revision than its own', () => {
  const client = new QueryClient();
  client.setQueryData(projectKey('study'), { revision: 'b' });
  client.setQueryData(projectsKey, [{ path: 'study' }]);
  renewBy(client, written({}));
  expect(isOld(client, projectKey('study'))).toBe(false);
  renewBy(client, written({ revision: 'c' }));
  expect(isOld(client, projectKey('study'))).toBe(true);
  expect(isOld(client, projectsKey)).toBe(false);
  // The project was deleted
  renewBy(client, written({ revision: null }));
  expect(isOld(client, projectsKey)).toBe(true);
});

test('what was read of a project or a piece that is renamed is so by its new name', () => {
  const client = new QueryClient();
  const disk = { name: 'disk', content: { type: 'gauss' } };
  client.setQueryData(pieceKey('study', 'psfs', 'disk'), disk);
  client.setQueryData(notesKey('study'), 'some');
  renewBy(client, written({ project: 'moved', moved_from: 'study' }));
  expect(client.getQueryData(pieceKey('moved', 'psfs', 'disk'))).toBe(disk);
  expect(client.getQueryData(notesKey('moved'))).toBe('some');
  const renamed = { folder: 'psfs', name: 'beam', before: 'disk' } as const;
  renewBy(client, written({ project: 'moved', renamed }));
  expect(client.getQueryData(pieceKey('moved', 'psfs', 'beam'))).toEqual({
    ...disk,
    name: 'beam',
  });
});

test('as the page starts, only what tells of the other changes is asked for again', () => {
  const client = new QueryClient();
  const followed = [projectsKey, projectKey('study'), runsQuery('study').queryKey];
  const keys = [...followed, notesKey('study')];
  for (const key of keys) client.setQueryData(key, []);
  renewAll(client, true);
  expect(keys.map((key) => isOld(client, key))).toEqual([true, true, true, false]);
  renewAll(client, false);
  expect(isOld(client, notesKey('study'))).toBe(true);
});
