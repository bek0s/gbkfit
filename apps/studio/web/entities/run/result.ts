// The result of a run in words: a value to the digits of its error, what its
// errors are, and its evidence.
import type { Evidence, FitError, FitResult } from '@/shared/api/contract';
import { readable, significant } from '@/shared/lib/format';

/** How far the error of a value reaches below and above it. */
export type Ends = Pick<FitError, 'below' | 'above'>;

/** A value (null: it is not finite), and its error (null: it has none). */
interface Estimated {
  value: number | null;
  error: Ends | null;
}

/**
 * A value as text: to the digits of its error, of which two are shown (see
 * errorsText), and at least four of its own.
 */
export function valueText({ value, error }: Estimated): string {
  if (value === null) return '–';
  const least = error ? Math.min(error.below, error.above) : 0;
  const magnitude = (x: number) => Math.floor(Math.log10(Math.abs(x)));
  const digits = value !== 0 && least > 0 ? magnitude(value) - magnitude(least) + 2 : 4;
  return readable(value, Math.min(Math.max(digits, 4), 12));
}

/**
 * The error of a value as text: ± one error, or, of the samples of a sampler,
 * one below and one above; with an exponent, if the value has one for being
 * large (see significant).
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

/** What the errors of a result are of (null: it has none). */
export function errorsOf({ values, bootstrap }: FitResult): FitError['kind'] | null {
  if (bootstrap) return 'bootstrap';
  // A covariance that constrains nothing gives no error
  return (
    values.find(({ error }) => error !== null)?.error?.kind ??
    (values.some(({ is_constrained }) => !is_constrained) ? 'covariance' : null)
  );
}

/** What the evidence of a result depends on. */
export const EVIDENCE_NOTE =
  'The evidence: it depends on the priors too, so it compares only fits with the same ranges and priors of the parameters they share';

/** The evidence of a result as text (e.g. '−11406.2 ± 0.37'). */
export function evidenceText({ log_z, log_z_error }: Evidence): string {
  return `${significant(log_z, 6)}${log_z_error === null ? '' : ` ± ${significant(log_z_error, 2)}`}`;
}
