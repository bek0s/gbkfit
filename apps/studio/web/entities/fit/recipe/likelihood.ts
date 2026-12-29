import type { Options } from '@/entities/library/schema';

// What a value that the data have and the model has not counts as, in errors. Maps have
// such values, as the velocity of a pixel without light, and need it.
const MISSING_RESIDUAL = 3;

// The setup of a fit whose likelihood is not given, with what a missing value counts as
export function withMissingResidual(setup: Options): Options {
  return setup.likelihoods === undefined
    ? { ...setup, likelihoods: { type: 'gauss', missing_residual: MISSING_RESIDUAL } }
    : setup;
}
