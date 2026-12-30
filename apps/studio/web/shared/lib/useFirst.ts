import { useRef } from 'react';

// The first value that was given, whatever the value becomes later. A screen uses it to start at a
// value that it does not know at once.
export function useFirst<T>(value: T | undefined): T | undefined {
  const first = useRef(value);
  first.current ??= value;
  return first.current;
}
