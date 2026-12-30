import { describe, expect, it } from 'vitest';
import type { FitProgress } from '@/shared/api/contract';
import { grown, stoppedText, timeLeft } from './progress';

const report = (stage: string, elapsed: number, done: number | null, total: number | null) => ({
  stage,
  elapsed,
  done,
  total,
});

describe('the reports of a run', () => {
  it('grow by what the events tell, which can be told already', () => {
    const told: FitProgress = {
      stage: 'fit',
      nevals: 5,
      elapsed: 2,
      merit: 'chi2',
      chi2: 4,
      best_chi2: 3,
      done: null,
      total: null,
      unit: null,
      step_models: null,
      is_final: false,
      best: { incl: 40 },
    };
    const { best, ...point } = told;
    const history = grown({ points: [], best: null }, told);
    expect(history).toEqual({ points: [point], best });
    expect(grown(history, { ...told, best: { incl: 41 } })).toBe(history);
    expect(grown(history, { ...told, nevals: 6 }).points).toHaveLength(2);
  });
});

describe('the time left of a fit', () => {
  it('is at the pace of its latest reports', () => {
    expect(timeLeft([report('fit', 0, 0, 100), report('fit', 10, 20, 100)])).toBe(40);
    // The bootstrap has a pace of its own
    const fit = report('fit', 60, null, null);
    expect(timeLeft([fit, report('bootstrap', 62, 1, 20)])).toBeNull();
    expect(timeLeft([fit, report('bootstrap', 62, 1, 20), report('bootstrap', 64, 2, 20)])).toBe(
      36,
    );
    // The run was resumed, and its earlier refits took no time in this run
    expect(timeLeft([report('bootstrap', 0.1, 4, 20), report('bootstrap', 0.2, 5, 20)])).toBeNull();
    expect(timeLeft([])).toBeNull();
  });
});

describe('where a fit was stopped', () => {
  it('is what its reports say', () => {
    const [step, uncertainty] = [
      { stage: 'fit', done: 41, total: 3000, unit: 'steps' },
      { stage: 'uncertainty', done: null, total: null, unit: null },
    ];
    expect(stoppedText([step, uncertainty])).toBe(
      'It was stopped after 41 of 3 000 steps: these are its best values until then.',
    );
    expect(
      stoppedText([step, uncertainty, { stage: 'bootstrap', done: 7, total: 200, unit: 'refits' }]),
    ).toBe(
      'Its bootstrap was stopped after 7 of 200 refits: its errors are those of the fit without it.',
    );
    expect(stoppedText([uncertainty])).toBe(
      'It was stopped: these are its best values until then.',
    );
  });
});
