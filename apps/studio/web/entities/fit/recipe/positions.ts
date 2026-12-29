// The sections of a setup that say something of each observation at its position: the
// data it is paired with, and what it sees. Null is nothing said, and a section that says
// nothing of any observation is left out.
import type { Options } from '@/entities/library/schema';

// What a section says of each of a number of observations
export function ofEach<T>(values: (T | null)[], count: number): (T | null)[] {
  return Array.from({ length: count }, (_, i) => values[i] ?? null);
}

// The setup with what one of these sections says
export function withPositions(
  setup: Options,
  section: 'datasets' | 'seen',
  values: unknown[],
): Options {
  const { [section]: _old, ...rest } = setup;
  return values.some((value) => value !== null) ? { ...rest, [section]: values } : rest;
}
