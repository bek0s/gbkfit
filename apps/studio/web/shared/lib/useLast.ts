// The latest value that was given. While the next value is not there yet, the screen keeps showing
// the last one instead of going blank.
import { useRef } from 'react';
import { useLasting } from './useLasting';

export function useLast<T>(value: T | undefined): T | undefined {
  const last = useRef(value);
  if (value !== undefined) last.current = value;
  return last.current;
}

// The value that changed last, of several that stand for the same thing. If two change at once, it
// is the later one in the list.
export function useNewest<T>(values: (T | undefined)[]): T | undefined {
  const before = useRef<(T | undefined)[]>([]);
  const newest = useRef<T | undefined>(undefined);
  values.forEach((value, i) => {
    if (value !== undefined && value !== before.current[i]) newest.current = value;
  });
  before.current = values;
  return newest.current;
}

// How long an error must last before it is shown (ms). A number that is half typed, e.g. the 4 of
// 460, can be an error for a moment.
const LASTING_MS = 500;

export interface LastAnswer<T> {
  data: T | undefined;
  // What has gone wrong since `data` came; null if nothing has
  error: Error | null;
  // Whether the picture should look out of date: there has been an error since, or the next answer
  // is late
  isStale: boolean;
}

// The last answer to a question that is asked again as the user edits, for a picture that shows the
// answer. The last answer and the last error both stay until the next answer comes, so that neither
// the picture nor its dimming flashes.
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
