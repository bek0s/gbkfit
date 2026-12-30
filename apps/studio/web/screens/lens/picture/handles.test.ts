import { expect, test } from 'vitest';
import type { LensParameter } from '@/shared/api/contract';
import { dotOf, handlesOf } from './handles';

const valued = (piece: string, values: Record<string, number | undefined>) =>
  Object.entries(values).map(([key, value]) => ({
    param: { key, name: `${piece}_${key}` } as LensParameter,
    value,
  }));

test('a shape has its ellipse once all its values are known, else its centre', () => {
  const known = { xpos: 1, ypos: 2, q: 0.8, posa: 30, theta_e: 1.2, other: 5 };
  expect(handlesOf(valued('main', known))).toMatchObject({
    kind: 'shape',
    names: { q: 'main_q' },
    values: { xpos: 1, ypos: 2, q: 0.8, posa: 30, theta_e: 1.2 },
  });
  expect(handlesOf(valued('main', { ...known, q: undefined }))).toEqual({
    kind: 'shape',
    names: { xpos: 'main_xpos', ypos: 'main_ypos' },
    values: { xpos: 1, ypos: 2 },
  });
});

test('a shear has its strength and its angle, or none', () => {
  expect(handlesOf(valued('outer', { gamma: 0.1, posa: 30 }))?.kind).toBe('shear');
  expect(handlesOf(valued('outer', { gamma: undefined, posa: 30 }))).toBeNull();
});

test('a dot marks a piece that has a centre that is known', () => {
  expect(dotOf('main', valued('main', { xpos: 1, ypos: 2 }), 'red')).toEqual({
    piece: 'main',
    x: 1,
    y: 2,
    colour: 'red',
  });
  expect(dotOf('main', valued('main', { xpos: undefined, ypos: 2 }), 'red')).toBeNull();
  expect(dotOf('outer', valued('outer', { gamma: 0.1, posa: 30 }), 'red')).toBeNull();
});
