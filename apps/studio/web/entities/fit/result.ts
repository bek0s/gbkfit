// The result of a fit (see the library's FitResult, fit/result.json of its
// run) as numbers: the estimates of its free parameters, with their errors,
// the limits that they ended at, and what is said of them in words.
import { isObject } from '@/entities/library/schema';
import { elementAt, keyName } from '@/entities/parameter/params';
import { readable, significant } from '@/shared/lib/format';

interface Solution {
  free: Record<string, number>;
  elements: Record<string, number>;
  // (the values worked out of the parameters, if its recipe has any)
  derived?: Record<string, number>;
  chi2: number | null;
  nresiduals: number | null;
  nfitted: number | null;
  reduced_chi2: number | null;
  aic: number | null;
  bic: number | null;
  // (the errors of the free values, and those that the data do not
  // constrain, which have none; raw_std: those of pixels all independent,
  // none of a run of an older version, whose errors are these)
  covariance?: {
    std?: Record<string, number | null>;
    derived_std?: Record<string, number | null>;
    unconstrained?: string[];
    at_bounds?: string[];
    scaled?: boolean;
    raw_std?: Record<string, number | null>;
  } | null;
}

// Something wrong with a result, in a line, and the free parameters that
// it is about, if of some (see the library's FitWarning)
export interface FitWarning {
  kind: 'no_light' | 'not_converged' | 'not_minimum' | 'unconstrained' | 'limits';
  message: string;
  elements: string[];
}

export interface FitResult {
  params: { properties?: Record<string, unknown>; priors?: unknown[] };
  units: Record<string, string>;
  // (what each element that repeats does so after, e.g. 360 of an angle)
  periods?: Record<string, number>;
  nevals: number;
  time: number;
  success: boolean;
  message: string;
  evidence: { log_z: number; log_z_error: number | null } | null;
  // (of samplers: the 16th, 50th and 84th percentiles of each element)
  posterior: Record<string, [number | null, number | null, number | null]> | null;
  // (its refits that found a best fit, those that failed, and the spread
  // of each element over them)
  bootstrap: { nsamples: number; nfailed: number; std: Record<string, number | null> } | null;
  // (of each dataset, the pixels that a beam covers, if the fit counts
  // them as independent; none of a run of an older version)
  beam_pixels?: (number | null)[];
  // (none of a run of an older version: see warningsOf)
  warnings?: FitWarning[];
  solutions: Solution[];
}

// The value of a free parameter of a result, or of a derived value, and its
// errors below and above it (null: none): of a sampler, the median of its samples and the
// range that holds 68% of them; of the other fitters, the best fit and
// the error of its covariance. Those of its bootstrap, if it has one,
// come first: the best fit, and its spread over the refits
export interface Estimate {
  value: number;
  below: number | null;
  above: number | null;
}

export function estimateOf(result: FitResult, name: string): Estimate {
  const best = result.solutions[0];
  const value = best.free[name] ?? best.derived?.[name];
  const spread = result.bootstrap?.std[name] ?? null;
  if (spread !== null) return { value, below: spread, above: spread };
  const [low, median, high] = result.posterior?.[name] ?? [null, null, null];
  if (low !== null && median !== null && high !== null)
    return { value: median, below: median - low, above: high - median };
  const std = best.covariance?.std?.[name] ?? best.covariance?.derived_std?.[name] ?? null;
  return { value, below: std, above: std };
}

// The error that a free parameter of a result would have, were every pixel
// independent and the errors of the data right (null: that is the one it
// has, or it has none of a covariance)
export function rawErrorOf(result: FitResult, name: string): number | null {
  if (result.bootstrap || result.posterior) return null;
  const { std, raw_std: raw } = result.solutions[0].covariance ?? {};
  const [given, alone] = [std?.[name] ?? null, raw?.[name] ?? null];
  return given === null || alone === null || Math.abs(given / alone - 1) < 0.05 ? null : alone;
}

// The limit of its range that a free parameter of a result ended at (null:
// neither), as the library finds it (see its FitWarning)
export function limitOf(result: FitResult, name: string): 'min' | 'max' | null {
  if (
    !warningsOf(result).some(({ kind, elements }) => kind === 'limits' && elements.includes(name))
  )
    return null;
  const property = propertyOf(result.params.properties ?? {}, name);
  const value = result.solutions[0].free[name];
  const to = (limit: 'min' | 'max') =>
    isObject(property) && typeof property[limit] === 'number'
      ? Math.abs(value - property[limit])
      : Infinity;
  return to('min') <= to('max') ? 'min' : 'max';
}

// How many pixels the widest beam of the data of a result covers, if the
// fit counts them as independent (0: it does not)
export function beamPixelsOf(result: FitResult): number {
  return Math.max(0, ...(result.beam_pixels ?? []).map((n) => n ?? 0));
}

// What is wrong with a result, though its fit ended, the worst first, as
// the library says it
export function warningsOf(result: FitResult): FitWarning[] {
  if (result.warnings) return result.warnings;
  // (a run of an older version: what it kept of it)
  const { unconstrained = [], at_bounds = [] } = result.solutions[0]?.covariance ?? {};
  return [
    ...(result.success
      ? []
      : [
          {
            kind: 'not_converged' as const,
            message: `it did not converge: ${result.message}`,
            elements: [],
          },
        ]),
    ...(unconstrained.length === 0
      ? []
      : [
          {
            kind: 'unconstrained' as const,
            message: `the data do not constrain ${unconstrained.join(', ')}`,
            elements: unconstrained,
          },
        ]),
    ...(at_bounds.length === 0
      ? []
      : [
          {
            kind: 'limits' as const,
            message: `at a limit: ${at_bounds.join(', ')}`,
            elements: at_bounds,
          },
        ]),
  ];
}

// The worst of what is wrong with a result, in a few words, and how much
// more is (null: nothing)
export function warnedText(warnings: FitWarning[]): string | null {
  if (warnings.length === 0) return null;
  return `${WARNED[warnings[0].kind]}${warnings.length > 1 ? ` +${warnings.length - 1}` : ''}`;
}

const WARNED: Record<FitWarning['kind'], string> = {
  no_light: 'no light on the data',
  not_converged: 'not converged',
  not_minimum: 'not at a minimum',
  unconstrained: 'not constrained',
  limits: 'at a limit',
};

// The value that a free parameter of a result started from (null: it had
// none, or its fitter, a sampler, does not start from it)
export function startOf(result: FitResult, name: string): number | null {
  if (result.posterior !== null) return null;
  const property = propertyOf(result.params.properties ?? {}, name);
  return isObject(property) && typeof property.value === 'number' ? property.value : null;
}

// The free parameters of a result that stayed at their starts, to the
// rounding of their values, while others moved: the model does not change
// with them, by a step of the fitter (one that starts near its best value
// moves a little)
export function unmovedOf(result: FitResult): Set<string> {
  const names = Object.keys(result.solutions[0].free);
  const unmoved = names.filter((name) => {
    const start = startOf(result, name);
    return (
      start !== null && Math.abs(result.solutions[0].free[name] - start) <= 1e-9 * Math.abs(start)
    );
  });
  return new Set(unmoved.length < names.length ? unmoved : []);
}

// The value of an estimate as text: to the digits of its error, of which
// two are shown (see errorsText), and at least four of its own
export function valueText({ value, below, above }: Estimate): string {
  const error = Math.min(below ?? Infinity, above ?? Infinity);
  const magnitude = (x: number) => Math.floor(Math.log10(Math.abs(x)));
  const digits =
    value !== 0 && error > 0 && Number.isFinite(error)
      ? magnitude(value) - magnitude(error) + 2
      : 4;
  return readable(value, Math.min(Math.max(digits, 4), 12));
}

// The errors of an estimate as text: ± one error, or, of the samples of a
// sampler, one below and one above; with an exponent, if the value has one
// for being large (see significant)
export function errorsText({ value, below, above }: Estimate): string {
  if (below === null || above === null) return '';
  const text = (error: number) =>
    Math.abs(value) >= 1e6 && error > 0
      ? error.toExponential(1).replace('.0e', 'e').replace('e+', 'e')
      : significant(error, 2);
  return below === above ? ` ± ${text(below)}` : ` −${text(below)} +${text(above)}`;
}

// The properties of an element of a parameter of a result (e.g.
// 'vt[3]'): its own, else those of its parameter (as the library keys
// them), of one with its own for each, its own
export function propertyOf(properties: Record<string, unknown>, name: string): unknown {
  if (name in properties) return properties[name];
  const property = properties[keyName(name)];
  const index = Number(name.slice(name.indexOf('[') + 1, -1));
  if (!Number.isInteger(index)) return property;
  return Array.isArray(property)
    ? property[index]
    : isObject(property)
      ? elementAt(property, index)
      : property;
}

// The unit of an element of a parameter of a result (e.g. 'vt[3]'): that
// of its parameter, by which the library keys them
export function unitOf(units: Record<string, string>, name: string): string | undefined {
  return units[name] ?? units[keyName(name)];
}

// What the evidence of a result depends on
export const EVIDENCE_NOTE =
  'The evidence: it depends on the priors too, so it compares only fits with the same ranges and priors of the parameters they share';

// The evidence of a result as text (e.g. '−11406.2 ± 0.37')
export function evidenceText({ log_z, log_z_error }: NonNullable<FitResult['evidence']>): string {
  return `${significant(log_z, 6)}${log_z_error === null ? '' : ` ± ${significant(log_z_error, 2)}`}`;
}
