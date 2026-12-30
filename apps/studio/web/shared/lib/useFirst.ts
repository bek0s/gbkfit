import { useRef } from 'react';

// The first of a value that was given, whatever it is later: what a screen starts at, once
// that is known
export function useFirst<T>(value: T | undefined): T | undefined {
  const first = useRef(value);
  first.current ??= value;
  return first.current;
}
