import { QueryClient } from '@tanstack/react-query';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { evaluationQuery } from '@/entities/evaluation/queries';
import { call } from '@/shared/api/client';
import type { EndedRun, FitProgress, RunningRun, Runs } from '@/shared/api/contract';
import { runChanged, runDeleted, runProgressed, runsQuery } from './queries';

vi.mock('@/shared/api/client', () => ({ call: vi.fn() }));

const place = (project: string, number: number, order: number) => ({
  id: `${project}/runs/disk/${number}`,
  project,
  setup: 'disk',
  number,
  created: '2026-01-01T12:00:00Z',
  order,
});
const running = (project: string, number: number, order: number): RunningRun => ({
  ...place(project, number, order),
  state: 'running',
  progress: null,
  can_resume: true,
});
const complete = (project: string, number: number, order: number): EndedRun => ({
  ...place(project, number, order),
  state: 'complete',
  updated: '2026-01-01T13:00:00Z',
  datasets: [],
  fitter: 'emcee',
  statistics: null,
  warnings: [],
  can_resume: false,
  has_posterior: true,
  data_revision: null,
  problem: null,
});
const progress = (done: number): FitProgress => ({
  stage: 'fit',
  nevals: done,
  elapsed: 1,
  merit: 'chi2',
  chi2: 2,
  best_chi2: 1,
  done,
  total: 10,
  unit: 'steps',
  step_models: 1,
  is_final: false,
  best: null,
});

// A project for each test (what was heard of one is kept), whose server
// answers these lists in turn, once each is asked for
let project = '';
let tests = 0;
function answers(...lists: Runs[]): { asked: () => number; answer: () => void } {
  const waiting: (() => void)[] = [];
  let asked = 0;
  vi.mocked(call).mockImplementation(
    () =>
      new Promise((resolve) => {
        const list = lists[Math.min(asked, lists.length - 1)];
        asked += 1;
        waiting.push(() => resolve(list as never));
      }),
  );
  return { asked: () => asked, answer: () => waiting.shift()?.() };
}
const later = () => new Promise((resolve) => setTimeout(resolve));

describe('the list of the runs of a project', () => {
  let client: QueryClient;
  const shown = () => client.getQueryData(runsQuery(project).queryKey);

  beforeEach(() => {
    client = new QueryClient();
    tests += 1;
    project = `project${tests}`;
  });

  it('is asked for again if a run ended while it was on its way', async () => {
    const server = answers(
      { order: 1, runs: [running(project, 1, 1)] },
      { order: 2, runs: [complete(project, 1, 2)] },
    );
    const list = client.fetchQuery(runsQuery(project));
    await later();
    runChanged(client, complete(project, 1, 2));
    server.answer();
    await later();
    expect(server.asked()).toBe(2);
    server.answer();
    expect((await list).runs).toEqual([complete(project, 1, 2)]);
  });

  it('keeps what it has if an event of before comes after it', async () => {
    const server = answers({ order: 5, runs: [complete(project, 1, 4)] });
    const list = client.fetchQuery(runsQuery(project));
    server.answer();
    await list;
    runChanged(client, running(project, 1, 3));
    runDeleted(client, {
      type: 'run-deleted',
      project,
      run_id: `${project}/runs/disk/1`,
      order: 2,
    });
    expect(shown()).toEqual({ order: 5, runs: [complete(project, 1, 4)] });
  });

  it('loses a run that is deleted, whose name is that of another later', () => {
    client.setQueryData(runsQuery(project).queryKey, {
      order: 3,
      runs: [complete(project, 1, 1), complete(project, 2, 3)],
    });
    const runId = `${project}/runs/disk/2`;
    const evaluated = evaluationQuery({
      kind: 'run',
      run_id: runId,
      observation_index: 0,
      part: null,
    }).queryKey;
    client.setQueryData(evaluated, {} as never);
    runDeleted(client, { type: 'run-deleted', project, run_id: runId, order: 4 });
    expect(shown()?.runs.map(({ number }) => number)).toEqual([1]);
    expect(client.getQueryData(evaluated)).toBeUndefined();
    runChanged(client, running(project, 2, 5));
    // (the deletion, told again by a list that was slow, is of before)
    runDeleted(client, { type: 'run-deleted', project, run_id: runId, order: 4 });
    expect(shown()).toEqual({
      order: 5,
      runs: [complete(project, 1, 1), running(project, 2, 5)],
    });
  });

  it('has a new run in its place, and the progress of one that runs', () => {
    client.setQueryData(runsQuery(project).queryKey, {
      order: 2,
      runs: [running(project, 1, 1), { ...complete(project, 1, 2), setup: 'wide', id: 'w' }],
    });
    runChanged(client, running(project, 2, 3));
    expect(shown()?.runs.map(({ setup, number }) => [setup, number])).toEqual([
      ['disk', 1],
      ['disk', 2],
      ['wide', 1],
    ]);
    runProgressed(client, {
      type: 'progress',
      project,
      run_id: `${project}/runs/disk/1`,
      order: 4,
      progress: progress(4),
    });
    expect(shown()?.order).toBe(3);
    expect(shown()?.runs[0]).toEqual({ ...running(project, 1, 1), progress: progress(4) });
  });

  it('gives its reports to those read before, but the first of a run that goes on', () => {
    const runId = `${project}/runs/disk/1`;
    const key = ['run', runId, 'progress', 1];
    const told = (done: number) =>
      runProgressed(client, {
        type: 'progress',
        project,
        run_id: runId,
        order: 1 + done,
        progress: progress(done),
      });
    client.setQueryData(runsQuery(project).queryKey, { order: 1, runs: [running(project, 1, 1)] });
    client.setQueryData(key, { points: [], best: null });
    told(1);
    expect(client.getQueryState(key)).toMatchObject({
      data: { points: [] },
      isInvalidated: true,
    });
    told(2);
    expect(client.getQueryData(key)).toMatchObject({ points: [{ nevals: 2 }] });
  });

  it('is not of a project that nobody asked for', () => {
    runChanged(client, running(project, 1, 1));
    expect(shown()).toBeUndefined();
  });
});
