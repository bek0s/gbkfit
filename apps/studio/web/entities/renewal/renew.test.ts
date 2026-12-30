import { QueryClient, QueryObserver } from '@tanstack/react-query';
import { expect, it, vi } from 'vitest';
import { dataFilesKey, dataHeadersKey } from '@/entities/dataset/files';
import { projectQuery } from '@/entities/project/queries';
import { call } from '@/shared/api/client';
import type { PieceSummary, Project } from '@/shared/api/contract';
import { draftQuery } from '@/shared/api/drafts';
import { startRenewal } from './renew';

vi.mock('@/shared/api/client', () => ({ call: vi.fn() }));

const piece = (folder: PieceSummary['folder'], name: string, modified: string): PieceSummary => ({
  folder,
  name,
  file: `study/${folder}/${name}.yaml`,
  type: null,
  modified,
});

const newClient = () => {
  const client = new QueryClient({ defaultOptions: { queries: { staleTime: Infinity } } });
  startRenewal(client);
  return client;
};

const project = (revision: string, pieces: PieceSummary[], ofData = ''): Project => ({
  path: 'study',
  name: 'study',
  problem: null,
  revision,
  data_revision: ofData,
  is_older: false,
  has_notes: false,
  pieces,
  links: [],
  pairs: [],
});

it('what is read of files of data is anew as they change, and stays as pieces do', async () => {
  const client = newClient();
  const indexes = [
    project('1', [], 'a'),
    project('2', [piece('lenses', 'sie', '2')], 'a'),
    project('3', [], 'b'),
  ];
  vi.mocked(call).mockImplementation((() => Promise.resolve(indexes.shift())) as never);
  const file = { kind: 'data-file', file: 'study/data/cube.fits' };
  const thumbnail = draftQuery('/renders/dataset-thumbnail', {
    project: 'study',
    dataset: 'cube',
    size: 64,
  });
  const ofModel = ['view-of', { kind: 'setup' }, 'its source', { view: 'planes' }];
  const ofData = [
    [...dataFilesKey, file.file, '{}'],
    [...dataHeadersKey, file.file, 0],
    ['view-of', file, null, { view: 'planes' }],
  ];
  for (const key of [...ofData, thumbnail.queryKey, ofModel]) client.setQueryData(key, {});
  const areOld = () => ofData.map((key) => client.getQueryState(key)?.isInvalidated);

  const read = () => client.fetchQuery({ ...projectQuery('study'), staleTime: 0 });
  await read();
  await read();
  expect(areOld()).toEqual([false, false, false]);
  await read();
  expect(areOld()).toEqual([true, true, true]);
  expect(client.getQueryData(thumbnail.queryKey)).toBeUndefined();
  expect(client.getQueryState(ofModel)?.isInvalidated).toBe(false);
});

it('what is worked out of a draft is anew as a piece that it may name changes', async () => {
  const client = newClient();
  const indexes = [
    project('1', [piece('psfs', 'beam', '1')]),
    project('2', [piece('psfs', 'beam', '2')]),
  ];
  const asked: string[] = [];
  vi.mocked(call).mockImplementation(((_: string, path: string) => {
    if (path === '/projects/{project}') return Promise.resolve(indexes.shift());
    asked.push(path);
    return Promise.resolve({ problems: [] });
  }) as never);

  const content = { instrument: { psf: 'beam' } };
  const observation = draftQuery('/descriptions/observation', { project: 'study', content });
  const elsewhere = draftQuery('/descriptions/observation', { project: 'other', content });
  const setup = draftQuery('/descriptions/setup', { project: 'study', setup: 'fit', content });
  const galaxy = draftQuery('/descriptions/galaxy', { project: 'study', content });
  await client.fetchQuery(projectQuery('study'));
  await Promise.all([
    client.fetchQuery(elsewhere),
    client.fetchQuery(setup),
    client.fetchQuery(galaxy),
  ]);
  const stop = new QueryObserver(client, observation).subscribe(() => {});
  await vi.waitFor(() => expect(client.getQueryData(observation.queryKey)).toBeDefined());
  asked.length = 0;

  await client.fetchQuery({ ...projectQuery('study'), staleTime: 0 });
  await vi.waitFor(() => expect(client.isFetching()).toBe(0));
  stop();
  // The answer on the screen is read again, and the other one is removed
  expect(asked).toEqual(['/descriptions/observation']);
  expect(client.getQueryData(setup.queryKey)).toBeUndefined();
  expect(client.getQueryData(elsewhere.queryKey)).toBeDefined();
  expect(client.getQueryData(galaxy.queryKey)).toBeDefined();
});
