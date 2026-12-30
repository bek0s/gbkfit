// Values that the page remembers in this browser, e.g. the recent projects and the hidden lists. A
// browser can refuse the storage, e.g. in a private window. The page then works as usual but
// forgets the values.
import { useEffect, useState } from 'react';

const PREFIX = 'gbkfit-studio:';

export function recall<T>(key: string, fallback: T): T {
  try {
    const text = localStorage.getItem(PREFIX + key);
    return text === null ? fallback : (JSON.parse(text) as T);
  } catch {
    return fallback;
  }
}

export function remember(key: string, value: unknown): void {
  try {
    localStorage.setItem(PREFIX + key, JSON.stringify(value));
  } catch {
    // The browser refuses the storage, so the value is not remembered
  }
}

// A state of a component that is remembered under a key
export function useRemembered<T>(key: string, initial: T) {
  const [value, setValue] = useState<T>(() => recall(key, initial));
  useEffect(() => remember(key, value), [key, value]);
  return [value, setValue] as const;
}
