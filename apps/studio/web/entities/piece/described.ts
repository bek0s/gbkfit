// The library's description of a piece, as it is saved or being edited.
import {
  useQuery,
  type QueryKey,
  type UseQueryOptions,
  type UseQueryResult,
} from '@tanstack/react-query';
import { useMemo } from 'react';
import { failureOf, type Problem } from '@/shared/lib/problems';

export type Described<Description> = UseQueryResult<Description> & {
  /**
   * Whether the description belongs to the piece as it is now. While the next description is on its
   * way, the previous one stays.
   */
  isCurrent: boolean;
  /** The problems of the piece. If the description has failed, that is one of them. */
  problems: Problem[];
};

/**
 * The description of a piece (see draftQuery). A failure of the server is added to the problems of
 * the piece.
 */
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
