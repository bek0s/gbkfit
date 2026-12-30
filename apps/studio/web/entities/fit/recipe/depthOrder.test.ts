import { expect, test } from 'vitest';
import { depthText, withDepthRenamed } from './depthOrder';

const fit = { depth_order: ['arm', { merger: ['a', 'b'] }, 'far'] };

test('a depth order is read from the front, with the galaxies of its groups', () => {
  expect(depthText(fit.depth_order)).toBe('arm › merger (a, b) › far');
});

test('a galaxy is renamed alone and in its group, and a group is not taken for one', () => {
  expect(withDepthRenamed(fit, 'b', 'c').depth_order).toEqual([
    'arm',
    { merger: ['a', 'c'] },
    'far',
  ]);
  expect(withDepthRenamed(fit, 'merger', 'c')).toEqual(fit);
});

test('a group left with one galaxy is that galaxy, and an order left with none is none', () => {
  expect(withDepthRenamed(fit, 'a', null).depth_order).toEqual(['arm', 'b', 'far']);
  expect(withDepthRenamed({ depth_order: ['a'], seen: null }, 'a', null)).toEqual({ seen: null });
});

test('a fit without an order stays as it is', () => {
  const none = { galaxies: ['a'] };
  expect(withDepthRenamed(none, 'a', 'b')).toBe(none);
});
