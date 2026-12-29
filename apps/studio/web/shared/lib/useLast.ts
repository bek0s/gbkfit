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

// The last answer to what is asked again as it changes, and what is wrong since
// (null: nothing), as a picture shows them: both stay while the next answer
// comes, so that neither the picture nor its dimming flashes.
export function useLastAnswer<T>({
  data,
  error,
  isPending,
  isPlaceholderData,
}: {
  data: T | undefined;
  error: Error | null;
  isPending: boolean;
  isPlaceholderData: boolean;
}): { data: T | undefined; error: Error | null } {
  const isAnswered = !isPending && !isPlaceholderData;
  const last = useLast(data);
  const lastError = useLast(isAnswered ? { error } : undefined)?.error ?? null;
  const isLasting = useLasting(lastError !== null, LASTING_MS);
  return { data: last, error: isLasting || last === undefined ? lastError : null };
}
