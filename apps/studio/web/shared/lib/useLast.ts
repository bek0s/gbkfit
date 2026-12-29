// The latest of a value that was given (e.g. the last picture drawn,
// while the next comes, or while what it is of cannot be drawn), so that
// a screen keeps what it shows rather than blanking it.
import { useRef } from 'react';
import { useLasting } from './useLasting';

export function useLast<T>(value: T | undefined): T | undefined {
  const last = useRef(value);
  if (value !== undefined) last.current = value;
  return last.current;
}

// How long there is an error before it is said (ms): not of a number half typed, e.g.
// the 4 of 460
const LASTING_MS = 500;

export interface LastAnswer<T> {
  data: T | undefined;
  // What is wrong since (null: nothing)
  error: Error | null;
  // Whether it is seen to be of before: there is an error since, or the next is late
  isStale: boolean;
}

// The last answer to what is asked again as it changes, as a picture shows it: it
// stays while the next one comes, as does what is wrong, so that neither the
// picture nor its dimming flashes.
export function useLastAnswer<T>({
  data,
  error,
  isPending,
  isPlaceholderData,
  isLate = false,
}: {
  data: T | undefined;
  error: Error | null;
  isPending: boolean;
  isPlaceholderData: boolean;
  isLate?: boolean;
}): LastAnswer<T> {
  const isAnswered = !isPending && !isPlaceholderData;
  const last = useLast(data);
  const lastError = useLast(isAnswered ? { error } : undefined)?.error ?? null;
  const isLasting = useLasting(lastError !== null, LASTING_MS);
  const said = isLasting || last === undefined ? lastError : null;
  return { data: last, error: said, isStale: said !== null || isLate };
}
