import { useDebouncedValue } from '@mantine/hooks';

/**
 * A value as it settles: once it has stood a while (ms), so that what the server works out of
 * it is not asked for at each step of an edit. The first that comes, of none (undefined or
 * null), is taken at once.
 */
export function useSettled<T>(value: T, wait: number): T {
  const [settled] = useDebouncedValue(value, wait);
  return settled ?? value;
}
