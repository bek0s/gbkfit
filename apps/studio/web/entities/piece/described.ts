// What the library says of a piece as it is edited, or saved: its description.
import {
  useQuery,
  type QueryKey,
  type UseQueryOptions,
  type UseQueryResult,
} from '@tanstack/react-query';
import { useMemo } from 'react';
import { failureOf, type Problem } from '@/shared/lib/problems';

export type Described<Description> = UseQueryResult<Description> & {
  /** Whether it is of the piece as it is now, not of the one before, which stays until then. */
  isCurrent: boolean;
  /** Its problems, and as one more, why it could not be described. */
  problems: Problem[];
};

/** A description (see draftQuery), whose failure is one of the problems of its piece. */
export function useDescribed<
  Description extends { problems: Problem[] },
  Data extends { problems: Problem[] },
  Key extends QueryKey,
>(options: UseQueryOptions<Description, Error, Data, Key>): Described<Data> {
  const query = useQuery(options);
  const { data, error, isPending, isPlaceholderData } = query;
  const problems = useMemo(
    () => [...(data?.problems ?? []), ...(error ? [failureOf(error)] : [])],
    [data, error],
  );
  return { ...query, isCurrent: !isPending && !isPlaceholderData, problems };
}
