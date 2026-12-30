// The sections of a setup with an item for each observation, in the same order: `datasets` for the
// data, and `seen` for the galaxies that the observation sees. An item is null if nothing is given.
// A section with only null is left out.
import type { Options } from '@/shared/lib/options';

// The items for this number of observations, with null for those that are missing
export function ofEach<T>(values: (T | null)[], count: number): (T | null)[] {
  return Array.from({ length: count }, (_, i) => values[i] ?? null);
}

// The setup with these items in the section
export function withPositions(
  setup: Options,
  section: 'datasets' | 'seen',
  values: unknown[],
): Options {
  const { [section]: _old, ...rest } = setup;
  return values.some((value) => value !== null) ? { ...rest, [section]: values } : rest;
}
