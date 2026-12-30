import type { Options } from '@/shared/lib/options';

// The residual, in errors, that counts where the data have a value and the model has none. A fit of
// maps needs it, because a pixel without light has no velocity.
const MISSING_RESIDUAL = 3;

// The setup with this option, if it has no section for the likelihood
export function withMissingResidual(setup: Options): Options {
  return setup.likelihoods === undefined
    ? { ...setup, likelihoods: { type: 'gauss', missing_residual: MISSING_RESIDUAL } }
    : setup;
}
