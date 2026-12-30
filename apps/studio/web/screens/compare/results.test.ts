import { expect, test } from 'vitest';
import { chi2On, observationOf, typeOfDataset, type Known } from './results';

// A result of a run that fitted datasets, with the reduced χ² of its fit and the χ² per point of
// each dataset
const known = (datasets: string[], chi2 = 1.5, perPoint: number[] = []) =>
  ({
    result: {
      run: {
        setup: 'disk',
        datasets: datasets.map((name, i) => ({ name, observation_index: i })),
      },
      datasets: datasets.map((name, observationIndex) => ({ name, observationIndex })),
    },
    detail: { observations: datasets.map((name) => ({ type: `${name}_type` })) },
    fit: { statistics: { reduced_chi2: chi2 } },
    evaluation: {
      data: { statistics: { observations: perPoint.map((one) => ({ chi2_per_point: one })) } },
    },
  }) as unknown as Known;

test('a dataset is seen through the observation that the fit paired it with', () => {
  const { result } = known(['co', 'hi']);
  expect([observationOf(result, 'hi'), observationOf(result, 'halpha')]).toEqual([1, undefined]);
});

test('the χ² on a dataset fitted alone is that of the fit, else that of its points', () => {
  expect(chi2On(known(['hi'], 1.5, [1.4]), 'hi')).toBe(1.5);
  expect(chi2On(known(['co', 'hi'], 1.5, [1.4, 1.7]), 'hi')).toBe(1.7);
  expect(chi2On(known(['co', 'hi']), 'hi')).toBeNull();
  expect(chi2On(known(['co', 'hi'], 1.5, [1.4, 1.7]), 'halpha')).toBeNull();
});

test('the type of a dataset is that of the first result that fitted it', () => {
  expect(typeOfDataset([known(['co']), known(['co', 'hi'])], 'hi')).toBe('hi_type');
  expect(typeOfDataset([known(['co'])], 'hi')).toBeNull();
});
