// Questions that change faster than the server can answer, e.g. for the picture of a galaxy while
// the user drags one of its values.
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

/** How long to wait for an answer that is already out of date (ms). */
const PATIENCE_MS = 3000;

/** The shown answer is called late when the next one takes longer than this (ms). */
const NOTICED_MS = 1000;

/** It is no longer called late once an answer takes less than this (ms). */
const QUICK_MS = 500;

export type LiveQueryResult<Data> = UseQueryResult<Data> & {
  /** Whether a newer question than the one that was asked last waits for its turn. */
  isBehind: boolean;
  /** Whether the shown answer has been out of date for so long that the user notices. */
  isLate: boolean;
};

/**
 * A query that makes one call at a time. When an answer comes, the newest question is asked next,
 * and the questions in between are skipped. An answer that is out of date is awaited for a while
 * and then given up. `of` names the subject of the question, whatever its values are. When the
 * subject changes, the running call is given up at once. The cache drops the outdated answers about
 * the same subject.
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

  // The state lasts until an answer is quick again or nothing is awaited, so that the mark on the
  // picture does not flash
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

  return { ...query, isBehind, isLate: isLate && (isBehind || isPending || isPlaceholderData) };
}
