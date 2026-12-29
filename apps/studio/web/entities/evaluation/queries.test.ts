import { QueryClient, QueryObserver } from '@tanstack/react-query';
import { beforeEach, expect, it, vi } from 'vitest';
import { call } from '@/shared/api/client';
import { evaluationQuery, renewEvaluations, viewQuery, type Subject } from './queries';
import type { RequestOf } from './views';

vi.mock('@/shared/api/client', () => ({ call: vi.fn() }));

const setup = (size: number): Subject => ({
  kind: 'setup',
  project: 'study',
  setup: 'disk',
  content: { size },
  observation_index: 0,
  part: null,
});
const run: Subject = { kind: 'run', run_id: 'study/runs/disk/1', observation_index: 0, part: null };
const through: Subject = {
  kind: 'galaxy-through',
  project: 'study',
  content: {},
  values: {},
  observation: 'cube',
  shift: [0, 0],
  with_mock: false,
};
const channel = (channel: number): RequestOf<'planes'> => ({
  view: 'planes',
  item: null,
  kinds: ['model'],
  channel,
});

// A server whose models are of the revision given, and whose views are planes
// of their channel
let revision = '';
let refused = false;
const asked: string[] = [];
beforeEach(() => {
  [revision, refused] = ['a', false];
  asked.length = 0;
  vi.mocked(call).mockImplementation(((
    _: string,
    path: string,
    { body: { views } }: { body: { views: RequestOf<'planes'>[] } },
  ) => {
    asked.push(`${path} ${views.map(({ channel }) => channel).join()}`);
    const answers = views.map(({ channel }, i) =>
      refused
        ? { view: 'refused', problem: 'no channel' }
        : { view: 'planes', channel, planes: [{ kind: 'model', array: `${i}/model` }] },
    );
    const arrays = new Map(
      views.map(({ channel }, i) => [`${i}/model`, new Float32Array([channel])]),
    );
    return Promise.resolve({ header: { revision, views: answers }, arrays });
  }) as never);
});

// Show a view, as a screen does; returns what stops it
const show = (client: QueryClient, ...asks: Parameters<typeof viewQuery<'planes'>>) =>
  new QueryObserver(client, viewQuery<'planes'>(...asks)).subscribe(() => undefined);

it('has a model come with the views that are on the screen of the one before', async () => {
  const client = new QueryClient();
  const before = await client.fetchQuery(evaluationQuery(setup(1)));
  show(client, before, channel(3));
  await vi.waitFor(() => expect(client.isFetching()).toBe(0));
  revision = 'b';
  const now = await client.fetchQuery(evaluationQuery(setup(2)));
  expect(asked).toEqual(['/evaluations ', '/views 3', '/evaluations 3']);
  const { queryKey } = viewQuery<'planes'>(now, channel(3));
  expect(client.getQueryData(queryKey)?.of.model?.values).toEqual(new Float32Array([3]));
  // Another model has other views
  await client.fetchQuery(evaluationQuery(run));
  expect(asked.at(-1)).toBe('/evaluations ');
});

it('forgets the views of a model that was passed by, once nothing shows them', async () => {
  const client = new QueryClient();
  const before = await client.fetchQuery(evaluationQuery(setup(1)));
  const hide = show(client, before, channel(3));
  await vi.waitFor(() => expect(client.isFetching()).toBe(0));
  const { queryKey } = viewQuery<'planes'>(before, channel(3));
  revision = 'b';
  await client.fetchQuery(evaluationQuery(setup(2)));
  expect(client.getQueryData(queryKey)).toBeDefined();
  hide();
  revision = 'c';
  await client.fetchQuery(evaluationQuery(setup(3)));
  expect(client.getQueryData(queryKey)).toBeUndefined();
});

it('evaluates a model anew once a view of it is of files that changed', async () => {
  const client = new QueryClient();
  const model = await client.fetchQuery(evaluationQuery(setup(1)));
  revision = 'b';
  await client.fetchQuery(viewQuery<'planes'>(model, channel(0)));
  const { queryKey } = evaluationQuery(setup(1));
  expect(client.getQueryState(queryKey)?.isInvalidated).toBe(true);
});

it('fails a view that the server cannot make, for its reason', async () => {
  const client = new QueryClient();
  const model = await client.fetchQuery(evaluationQuery(setup(1)));
  refused = true;
  await expect(client.fetchQuery(viewQuery<'planes'>(model, channel(9)))).rejects.toThrow(
    'no channel',
  );
});

it('renews the models that may name the piece that changed', async () => {
  const renewedBy = async (folder: string, project = 'study') => {
    const client = new QueryClient();
    const subjects = [setup(1), through, run];
    for (const of of subjects) {
      await client.fetchQuery(evaluationQuery(of));
      new QueryObserver(client, { ...evaluationQuery(of), staleTime: Infinity }).subscribe(
        () => undefined,
      );
    }
    renewEvaluations(client, project, folder);
    return subjects
      .filter((of) => client.isFetching({ queryKey: evaluationQuery(of).queryKey }))
      .map(({ kind }) => kind);
  };
  expect(await renewedBy('datasets')).toEqual(['setup', 'galaxy-through']);
  expect(await renewedBy('galaxies')).toEqual(['setup']);
  expect(await renewedBy('setups')).toEqual([]);
  expect(await renewedBy('datasets', 'other')).toEqual([]);
});
