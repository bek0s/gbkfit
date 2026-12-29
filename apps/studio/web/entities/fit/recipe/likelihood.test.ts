import { expect, test } from 'vitest';
import { withMissingResidual } from './likelihood';

test('a fit without a likelihood of its own is given the residual of a missing value', () => {
  expect(withMissingResidual({ observations: ['maps'] })).toEqual({
    observations: ['maps'],
    likelihoods: { type: 'gauss', missing_residual: 3 },
  });
  const own = { observations: ['maps'], likelihoods: { type: 'gauss', missing_residual: 5 } };
  expect(withMissingResidual(own)).toEqual(own);
});
