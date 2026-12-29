import { describe, expect, it } from 'vitest';
import type { Render, Snapshot } from '@/shared/api/contract';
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
  server: {
    name: 'gbkfit-server',
    version: '1',
    instance: 'one',
    workspace: { folder: '/data', name: 'data', is_project: false },
    pages: ['studio'],
  },
  renders: [],
  preparations: [],
  runs: [],
  preferences: { file: '', values: {} },
  ...more,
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
});
