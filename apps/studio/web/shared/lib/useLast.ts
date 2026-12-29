// The latest of a value that was given (e.g. the last picture drawn,
// while the next comes, or while what it is of cannot be drawn), so that
// a screen keeps what it shows rather than blanking it.
import { useRef } from 'react';

export function useLast<T>(value: T | undefined): T | undefined {
  const last = useRef(value);
  if (value !== undefined) last.current = value;
  return last.current;
}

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
  return {
    data: useLast(data),
    error: useLast(isAnswered ? { error } : undefined)?.error ?? null,
  };
}
