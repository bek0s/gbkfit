import { expect, test } from 'vitest';
import {
  boardKindOf,
  boardKindOfType,
  centreOf,
  channelTextOf,
  mapItemOf,
  subjectOf,
  type BoardModel,
} from './models';

const CUBE = { name: 'spectra', axes: ['spectral', 'y', 'x'], shape: [30, 20, 10] };
const MAP = { name: 'moment1', axes: ['y', 'x'], shape: [20, 10] };

const model = (evaluated: object, part?: boolean) => ({ evaluated, part }) as BoardModel;

test('a board draws an observation by what it measures, and where', () => {
  const types = [
    'pixel_spectra',
    'pixel_moments',
    'pixel_brightness',
    'slit_spectra',
    'region_spectra',
    'region_moments',
    'visibilities',
  ];
  expect(types.map(boardKindOfType)).toEqual([
    'cube',
    'maps',
    'maps',
    'slit',
    'regions',
    null,
    null,
  ]);
  expect(boardKindOfType(null)).toBeNull();
});

test('spectra along a slit are not a map, though they have two axes', () => {
  const items = [{ name: 'spectra', axes: ['spectral', 'position'], shape: [30, 12] }];
  expect(boardKindOf(model({ observation_type: 'slit_spectra', items }))).toBe('slit');
});

test('an evaluated observation is drawn by its items', () => {
  const cube = model({ observation_type: 'pixel_spectra', items: [CUBE] });
  const maps = model({ observation_type: 'pixel_moments', items: [MAP] });
  expect([boardKindOf(cube), boardKindOf(maps)]).toEqual(['cube', 'maps']);
  expect([mapItemOf(cube), mapItemOf(maps)]).toEqual([CUBE, MAP]);
});

test('a view is about the part that is shown, if there is one', () => {
  const [whole, part] = [model({}), model({}, true)];
  expect(subjectOf([whole, part])).toBe(part);
  expect(subjectOf([whole])).toBe(whole);
});

test('the centre of a model is at the pixel of its place on the sky', () => {
  const frame = { step: [-2, 2] as [number, number], rpix: [10, 20] as [number, number], rota: 0 };
  const placed = model({ placement: { centre: [4, 6] } });
  expect(centreOf(placed, frame)).toEqual([8, 23]);
  expect(centreOf(placed, null)).toBeNull();
  expect(centreOf(model({ placement: null }), frame)).toBeNull();
});

test('a channel is named by its velocity, or by its number', () => {
  const axis = { values: [1000, 1012.5], unit: 'km/s' };
  expect(channelTextOf(model({ spectral_axis: axis }), 1)).toBe('1013 km/s');
  expect(channelTextOf(model({ spectral_axis: null }), 1)).toBe('Channel 1');
});
