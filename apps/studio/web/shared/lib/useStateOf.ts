import { useState } from 'react';

// A state that belongs to another value, e.g. to the options that are shown. When that value
// changes, the state goes back to its start.
export function useStateOf<T>(of: unknown, start: T): [T, (value: T) => void] {
  const [held, setHeld] = useState({ of, value: start });
  const isOfThis = Object.is(held.of, of);
  if (!isOfThis) setHeld({ of, value: start });
  return [isOfThis ? held.value : start, (value) => setHeld((now) => ({ ...now, value }))];
}
