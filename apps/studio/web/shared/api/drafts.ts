// What the server works out of a piece or a setup as it is edited, or saved:
// what the library says of it (its /descriptions), and its pictures and curves
// (its /renders). Each is asked for by what it is of, and kept by it.
import { keepPreviousData, queryOptions, skipToken } from '@tanstack/react-query';
import { call } from './client';
import type { paths } from './contract';

/** Those that are asked for by a value, not by a file that is sent. */
export type DraftPath = Extract<keyof paths, `/descriptions/${string}` | `/renders/${string}`> &
  keyof {
    [P in keyof paths as paths[P] extends Asked<unknown> ? P : never]: true;
  };

interface Asked<Body> {
  post: { requestBody: { content: { 'application/json': Body } } };
}

export type DraftBody<P extends DraftPath> = paths[P] extends Asked<infer Body> ? Body : never;

const KIND = 'draft';

/** Whether a key of the cache is that of what is worked out of a draft. */
export const isOfDraft = (
  queryKey: readonly unknown[],
): queryKey is readonly [string, DraftPath, { project?: string } | null] => queryKey[0] === KIND;

/**
 * What the server works out by a path, of a body (null: of nothing). As the
 * draft changes, what is known of the one before stays until the next comes.
 */
export const draftQuery = <P extends DraftPath>(path: P, body: DraftBody<P> | null) =>
  queryOptions({
    queryKey: [KIND, path, body] as const,
    queryFn:
      body === null ? skipToken : ({ signal }) => call('post', path, { body, signal } as never),
    placeholderData: keepPreviousData,
    retry: false,
  });
