// What a picture or a plot of a board compares.
import type { EvaluatedItem } from '@/shared/api/contract';

// The data and their errors, and of each model its values and its residuals
// as shown, each as far as it is read. One of them is e.g. a channel, a cut
// or a spectrum.
export interface Compared<T> {
  data?: T;
  error?: T;
  models: { model?: T; residual?: T }[];
}

// The same of what one of them is made into
export function mapped<T, U>(
  { data, error, models }: Compared<T>,
  into: (one: T) => U,
): Compared<U> {
  const made = (one: T | undefined) => (one === undefined ? undefined : into(one));
  return {
    data: made(data),
    error: made(error),
    models: models.map(({ model, residual }) => ({ model: made(model), residual: made(residual) })),
  };
}

// Whether the data, their errors and the models of an item are all read
export function isRead({ data, error, models }: Compared<unknown>, item: EvaluatedItem): boolean {
  return (
    models.every(({ model }) => model !== undefined) &&
    (data !== undefined || !item.kinds.includes('data')) &&
    (error !== undefined || !item.kinds.includes('error'))
  );
}
