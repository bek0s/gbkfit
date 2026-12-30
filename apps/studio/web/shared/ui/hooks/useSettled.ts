import { useDebouncedValue } from '@mantine/hooks';

/**
 * A value that follows another value only after that value has stayed the same for a while (ms).
 * With it the server is not asked at every step of an edit. The first value after undefined or null
 * is taken at once.
 */
export function useSettled<T>(value: T, wait: number): T {
  const [settled] = useDebouncedValue(value, wait);
  return settled ?? value;
}
