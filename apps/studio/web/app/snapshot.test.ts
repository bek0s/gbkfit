import { describe, expect, it } from 'vitest';
import type { AnyRun, EndedRun, Render, Run, RunningRun, Snapshot } from '@/shared/api/contract';
import { after } from './snapshot';

const render = (id: string, order: number, more: Partial<Render> = {}): Render => ({
  id,
  order,
  title: `galaxy ${id}`,
  stage: 'waiting',
  state: 'running',
  started: '2026-01-01T12:00:00Z',
  ...more,
});

const snapshot = (more: Partial<Snapshot> = {}): Snapshot => ({
  type: 'snapshot',
  order: 0,
  server: {
    name: 'gbkfit-server',
    version: '1',
    instance: 'one',
    workspace: { path: '/data', name: 'data', is_project: false },
    pages: ['studio'],
  },
  renders: [],
  preparations: [],
  runs: [],
  preferences: { file: '', order: 0, values: {} },
  ...more,
});

const place = (number: number) => ({
  id: `project/runs/disk/${number}`,
  project: 'project',
  setup: 'disk',
  number,
  created: '2026-01-01T12:00:00Z',
  order: number,
});
const running = (number: number): RunningRun => ({
  ...place(number),
  state: 'running',
  progress: null,
  can_resume: false,
});
const complete = (number: number): EndedRun => ({
  ...place(number),
  state: 'complete',
  updated: '2026-01-01T13:00:00Z',
  datasets: [],
  fitter: 'emcee',
  statistics: null,
  warnings: [],
  can_resume: false,
  has_posterior: false,
  data_revision: null,
  problem: null,
});

describe('a snapshot after an event', () => {
  it('is the last one told', () => {
    const next = snapshot({ renders: [render('a', 1)] });
    expect(after(null, next)).toBe(next);
    expect(after(snapshot(), next)).toBe(next);
  });

  it('is none before the first', () => {
    expect(after(null, { type: 'render', render: render('a', 1) })).toBeNull();
  });

  it('has the renders that run, in the order they began', () => {
    const before = snapshot({ renders: [render('a', 1), render('b', 2)] });
    const reached = after(before, {
      type: 'render',
      render: render('a', 3, { stage: 'evaluating' }),
    });
    expect(reached?.renders.map(({ id, stage }) => [id, stage])).toEqual([
      ['a', 'evaluating'],
      ['b', 'waiting'],
    ]);
    const begun = after(reached, { type: 'render', render: render('c', 4) });
    const ended = after(begun, { type: 'render', render: render('a', 5, { state: 'complete' }) });
    expect(ended?.renders.map(({ id }) => id)).toEqual(['b', 'c']);
  });

  const runsAfter = (runs: Run[], ...changed: AnyRun[]) =>
    changed
      .reduce<Snapshot | null>((now, run) => after(now, { type: 'run', run }), snapshot({ runs }))
      ?.runs.map(({ number, state }) => [number, state]);

  it('has the runs that are going, and the last at the end of those that ended', () => {
    expect(runsAfter([running(1), running(2)], complete(1), running(3))).toEqual([
      [2, 'running'],
      [1, 'complete'],
      [3, 'running'],
    ]);
    // (one that goes on is no longer among those that ended)
    expect(runsAfter([complete(1), complete(2)], running(1), complete(1))).toEqual([
      [2, 'complete'],
      [1, 'complete'],
    ]);
  });

  it('has the last 8 runs that ended, and none that ended before they were followed', () => {
    const ended = [1, 2, 3, 4, 5, 6, 7, 8].map(complete);
    expect(runsAfter([...ended, running(9)], complete(9))?.map(([number]) => number)).toEqual([
      2, 3, 4, 5, 6, 7, 8, 9,
    ]);
    expect(runsAfter([running(1)], complete(5))).toEqual([[1, 'running']]);
  });

  it('has no run that is deleted, or can no longer be read', () => {
    const before = snapshot({ runs: [complete(1), complete(2)] });
    const { id, project, setup, number, order } = place(1);
    const problem = 'its gbkfit.json cannot be read';
    expect(
      runsAfter(before.runs, { state: 'unreadable', id, project, setup, number, order, problem }),
    ).toEqual([[2, 'complete']]);
    expect(after(before, { type: 'run-deleted', project, run_id: id, order: 9 })?.runs).toEqual([
      complete(2),
    ]);
  });
});
