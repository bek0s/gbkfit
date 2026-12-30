import { expect, test } from 'vitest';
import { viewOf, type ViewAnswer } from './views';

const answer = (view: object) => view as ViewAnswer;

test('the maps of moments are by the kind of array that they are of, and by their name', () => {
  const arrays = new Map(['d0', 'd1', 'm0'].map((name, i) => [name, Float32Array.of(i)]));
  const maps = [
    { kind: 'data', name: 'moment0', array: 'd0' },
    { kind: 'data', name: 'moment1', array: 'd1' },
    { kind: 'model', name: 'moment0', array: 'm0' },
  ];
  const { of } = viewOf('moments', answer({ view: 'moments', maps }), arrays);
  expect([...of.data!.keys()]).toEqual(['moment0', 'moment1']);
  expect(of.model!.get('moment0')).toBe(arrays.get('m0'));
  expect(of.error).toBeUndefined();
});

test('the channels of a diagram without a spectral axis are their numbers', () => {
  const pv = {
    view: 'pv',
    diagrams: [{ kind: 'data', array: 'd' }],
    positions: [-1, 0, 1],
    pixel_scale: 2,
    spectral_axis: null,
  };
  const { of } = viewOf('pv', answer(pv), new Map([['d', new Float32Array(6)]]));
  expect(of.data).toMatchObject({ spectral: [0, 1], unit: null, step: 2 });
});

test('a view that is refused says why', () => {
  const refused = answer({ view: 'refused', problem: 'no channels' });
  expect(() => viewOf('planes', refused, new Map())).toThrow('no channels');
});
