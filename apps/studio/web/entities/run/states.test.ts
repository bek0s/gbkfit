import { describe, expect, it } from 'vitest';
import type { AnyRun, EndedRun } from '@/shared/api/contract';
import { hasResult, signOf } from './states';

const place = {
  id: 'project/runs/disk/1',
  project: 'project',
  setup: 'disk',
  number: 1,
  created: '2026-01-01T12:00:00Z',
  order: 1,
};
const ended = (more: Partial<EndedRun> = {}): EndedRun => ({
  ...place,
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
  ...more,
});
const warning = (kind: 'limits' | 'not_minimum' | 'small_errors', message: string) => ({
  kind,
  message,
  elements: [],
});

describe('the state of a run', () => {
  it('is a word and a sign', () => {
    const waits: AnyRun = { ...place, state: 'queued' };
    expect(signOf(waits)).toEqual({ word: 'Waiting', sign: '◌', state: 'queued', warning: null });
    expect(signOf(ended()).word).toBe('Done');
    expect(signOf(ended({ state: 'stopped' })).word).toBe('Stopped');
  });

  it('of a run that failed, or cannot be read, says why', () => {
    const problem = 'it never started';
    const failed = { word: 'Failed', sign: '✕', state: 'failed', warning: problem };
    expect(signOf(ended({ state: 'failed', problem }))).toEqual(failed);
    expect(signOf({ ...place, state: 'unreadable', problem })).toEqual({
      ...failed,
      word: 'Unreadable',
    });
  });

  it('of a run that is done says the worst of its result, and how much more is wrong', () => {
    const warnings = [warning('not_minimum', 'it stopped before'), warning('limits', 'at b')];
    expect(signOf(ended({ warnings }))).toEqual({
      word: 'Not at a minimum +1',
      sign: '!',
      state: 'warned',
      warning: 'it stopped before\nat b',
    });
    expect(signOf(ended({ state: 'stopped', warnings })).word).toBe('Stopped');
  });

  it('says of a fit that went well that its errors are too small', () => {
    const small = warning('small_errors', 'its errors are too small');
    expect(signOf(ended({ warnings: [small] }))).toMatchObject({
      word: 'Errors too small',
      state: 'warned',
    });
    const warnings = [warning('limits', 'at b'), small];
    expect(signOf(ended({ warnings })).word).toBe('At a limit +1');
  });
});

it('a run has a result if its fit has solutions', () => {
  const statistics = { reduced_chi2: 1, bic: 2, npoints: 3 };
  expect(hasResult(ended({ state: 'stopped', statistics }))).toBe(true);
  expect(hasResult(ended())).toBe(false);
  expect(hasResult({ ...place, state: 'queued' })).toBe(false);
});
