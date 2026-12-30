// What the server computes from a piece or a setup, saved or still being edited: the descriptions
// from the library (/descriptions), and the pictures and curves (/renders). The cache keeps each
// answer under the path and the body of the question.
import { keepPreviousData, queryOptions, skipToken } from '@tanstack/react-query';
import { call } from './client';
import type { paths } from './contract';

/** The paths of these questions. A path that takes a file is not one of them. */
export type DraftPath = Extract<keyof paths, `/descriptions/${string}` | `/renders/${string}`> &
  keyof {
    [P in keyof paths as paths[P] extends Asked<unknown> ? P : never]: true;
  };

interface Asked<Body> {
  post: { requestBody: { content: { 'application/json': Body } } };
}

export type DraftBody<P extends DraftPath> = paths[P] extends Asked<infer Body> ? Body : never;

const KIND = 'draft';

/** Whether an entry of the cache is one of these answers. */
export const isOfDraft = (
  queryKey: readonly unknown[],
): queryKey is readonly [string, DraftPath, { project?: string } | null] => queryKey[0] === KIND;

/**
 * The query for one of these answers. Nothing is asked while the body is null. While the user
 * edits, the previous answer stays until the next one comes.
 */
export const draftQuery = <P extends DraftPath>(path: P, body: DraftBody<P> | null) =>
  queryOptions({
    queryKey: [KIND, path, body] as const,
    queryFn:
      body === null ? skipToken : ({ signal }) => call('post', path, { body, signal } as never),
    placeholderData: keepPreviousData,
    retry: false,
  });
