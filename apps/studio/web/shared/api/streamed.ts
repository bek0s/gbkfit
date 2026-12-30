// What the server reports by its events, as it is now (see app/stream.ts). The events fill these
// entries of the cache. The page never asks for them.
import { queryOptions, skipToken } from '@tanstack/react-query';
import { tokenUrl } from './client';
import type { Preparation, Render, Run } from './contract';

/** The URL of the stream of events. */
export const eventsUrl = (): string => tokenUrl('/events');

/** The renders that take longer than a moment, in the order in which they began. */
export const rendersQuery = queryOptions<Render[]>({ queryKey: ['renders'], queryFn: skipToken });

/** The preparations of data, the oldest first. */
export const preparationsQuery = queryOptions<Preparation[]>({
  queryKey: ['preparations'],
  queryFn: skipToken,
});

/**
 * The runs of all projects that are waiting or running, and the runs that ended last. The latest is
 * at the end.
 */
export const recentRunsQuery = queryOptions<Run[]>({
  queryKey: ['recent-runs'],
  queryFn: skipToken,
});
