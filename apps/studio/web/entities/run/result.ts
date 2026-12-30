// The result of a run as text: the values rounded to their errors, the kind of the errors, and the
// evidence.
import type { Evidence, FitError, FitResult } from '@/shared/api/contract';
import { readable, significant } from '@/shared/lib/format';

/** The error of a value below and above it. */
export type Ends = Pick<FitError, 'below' | 'above'>;

/**
 * A value with its error. The value is null if it is not finite, and the error is null if there is
 * none.
 */
interface Estimated {
  value: number | null;
  error: Ends | null;
}

/**
 * A value as text. It is rounded like its error, which has two digits (see errorsText), but it has
 * at least four digits.
 */
export function valueText({ value, error }: Estimated): string {
  if (value === null) return '–';
  const least = error ? Math.min(error.below, error.above) : 0;
  const magnitude = (x: number) => Math.floor(Math.log10(Math.abs(x)));
  const digits = value !== 0 && least > 0 ? magnitude(value) - magnitude(least) + 2 : 4;
  return readable(value, Math.min(Math.max(digits, 4), 12));
}

/**
 * The error of a value as text. It is ± one number, or one number below and one above if they
 * differ, as for a sampler. A large value has an exponent (see significant), and then its error has
 * one too.
 */
export function errorsText({ value, error }: Estimated): string {
  if (value === null || error === null) return '';
  const { below, above } = error;
  const text = (one: number) =>
    Math.abs(value) >= 1e6 && one > 0
      ? one.toExponential(1).replace('.0e', 'e').replace('e+', 'e')
      : significant(one, 2);
  return below === above ? ` ± ${text(below)}` : ` −${text(below)} +${text(above)}`;
}

/** The kind of the errors of a result; null if it has no errors. */
export function errorsOf({ values, bootstrap }: FitResult): FitError['kind'] | null {
  if (bootstrap) return 'bootstrap';
  // A covariance has no errors if the data constrain none of the values
  return (
    values.find(({ error }) => error !== null)?.error?.kind ??
    (values.some(({ is_constrained }) => !is_constrained) ? 'covariance' : null)
  );
}

/** A caution about the evidence. */
export const EVIDENCE_NOTE =
  'The evidence: it depends on the priors too, so it compares only fits with the same ranges and priors of the parameters they share';

/** The evidence of a result as text, e.g. '−11406.2 ± 0.37'. */
export function evidenceText({ log_z, log_z_error }: Evidence): string {
  return `${significant(log_z, 6)}${log_z_error === null ? '' : ` ± ${significant(log_z_error, 2)}`}`;
}
