import { expect, test } from 'vitest';
import { datasetOf, freeObservation, withDatasetAdded } from './datasets';

test('a dataset is added to the first observation without one', () => {
  const setup = { observations: ['near', 'far', 'wide'], datasets: ['cube', null, null] };
  const added = withDatasetAdded(setup, 'image');
  expect([0, 1, 2].map((i) => datasetOf(added, i))).toEqual(['cube', 'image', null]);
  expect(freeObservation(added)).toBe(2);
});

test('a dataset is added to the only observation of a fit without data', () => {
  expect(datasetOf(withDatasetAdded({ observations: 'near' }, 'cube'), 0)).toBe('cube');
});

test('no dataset is added if each observation has its own, or there is none', () => {
  const full = { observations: ['near'], datasets: ['cube'] };
  expect(withDatasetAdded(full, 'image')).toBe(full);
  expect(freeObservation(full)).toBeNull();
  expect(withDatasetAdded({}, 'image')).toEqual({});
});
