// A value of a result, for the tests.
import type { ResultValue } from '@/shared/api/contract';
import type { Ends } from './result';

type Own = Partial<Omit<ResultValue, 'error'>> & { error?: Ends | null };

/** A free value of nothing in particular, but for what is said of it. */
export function resultValue(name: string, value: number, { error = null, ...own }: Own = {}) {
  return {
    name,
    parameter: name.replace(/\[\d+\]$/, ''),
    title: null,
    item: '',
    owner: [],
    state: 'free',
    tie: null,
    unit: null,
    definition: null,
    period: null,
    radius: null,
    start: null,
    limits: null,
    value,
    estimate: 'best_fit',
    best_fit: value,
    error: error && {
      kind: 'covariance',
      ...error,
      level: 0.68,
      counts_beam: true,
      is_scaled: false,
      unscaled: null,
    },
    is_constrained: true,
    at_limit: null,
    is_unmoved: false,
    ...own,
  } satisfies ResultValue as ResultValue;
}
