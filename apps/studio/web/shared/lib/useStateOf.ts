import { useState } from 'react';

// A state that is of something, e.g. of the options shown: it is back at its start as that
// becomes another
export function useStateOf<T>(of: unknown, start: T): [T, (value: T) => void] {
  const [held, setHeld] = useState({ of, value: start });
  const isOfThis = Object.is(held.of, of);
  if (!isOfThis) setHeld({ of, value: start });
  return [isOfThis ? held.value : start, (value) => setHeld((now) => ({ ...now, value }))];
}
