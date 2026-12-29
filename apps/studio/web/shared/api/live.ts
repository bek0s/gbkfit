// The answer to what changes faster than it is answered, e.g. the picture of a galaxy
// while a number of it moves.
import {
  hashKey,
  skipToken,
  useQuery,
  useQueryClient,
  type QueryKey,
  type UseQueryOptions,
  type UseQueryResult,
} from '@tanstack/react-query';
import { useEffect, useEffectEvent, useRef, useState } from 'react';

/** How long an answer that is out of date is waited for (ms). */
const PATIENCE_MS = 3000;

/** What shows is seen to be behind once an answer takes this long (ms) ... */
const NOTICED_MS = 1000;

/** ... until one comes within this (ms). */
const QUICK_MS = 500;

export type LiveQueryResult<Data> = UseQueryResult<Data> & {
  /** Whether what shows is behind for so long that it is noticed. */
  isLate: boolean;
};

/**
 * A query one call at a time: the latest is asked for as soon as the one before is
 * answered, those in between never. An answer that is out of date is given up after a
 * while, and at once if it is of something else (of: what it is of, whatever its values).
 * Those of the same that were passed by are forgotten.
 */
export function useLiveQuery<Answer, Data, Key extends QueryKey>(
  options: UseQueryOptions<Answer, Error, Data, Key>,
  of?: string | number,
): LiveQueryResult<Data> {
  const client = useQueryClient();
  const hash = hashKey(options.queryKey);
  const [asked, setAsked] = useState({ options, of, hash });
  const query = useQuery(asked.options);
  const { isFetching, isPending, isPlaceholderData } = query;

  const isBehind = asked.hash !== hash;
  const isOther = asked.of !== of || options.queryFn === skipToken;
  if (isBehind && (isOther || !isFetching)) setAsked({ options, of, hash });

  const giveUp = useEffectEvent(() => setAsked({ options, of, hash }));
  useEffect(() => {
    if (!isBehind) return;
    const timer = setTimeout(giveUp, PATIENCE_MS);
    return () => clearTimeout(timer);
  }, [isBehind, asked]);

  const before = useRef(asked);
  useEffect(() => {
    const passed = before.current;
    before.current = asked;
    if (passed.hash !== asked.hash && passed.of === asked.of)
      client.removeQueries({ queryKey: passed.options.queryKey, exact: true, type: 'inactive' });
  }, [asked, client]);

  // (it lasts until an answer is quick again, or none is awaited, so as not to flash)
  const [isLate, setIsLate] = useState(false);
  useEffect(() => {
    if (!isFetching) {
      setIsLate(false);
      return;
    }
    const since = performance.now();
    const timer = setTimeout(() => setIsLate(true), NOTICED_MS);
    return () => {
      clearTimeout(timer);
      if (performance.now() - since < QUICK_MS) setIsLate(false);
    };
  }, [asked, isFetching]);

  return { ...query, isLate: isLate && (isBehind || isPending || isPlaceholderData) };
}
