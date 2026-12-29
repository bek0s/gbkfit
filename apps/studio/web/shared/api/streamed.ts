// What the events of the server keep as it is now (see app/stream.ts): it is
// read where it is shown, and never asked for.
import { queryOptions, skipToken } from '@tanstack/react-query';
import { tokenUrl } from './client';
import type { Preparation, Render, Run } from './contract';

/** The address of the events. */
export const eventsUrl = (): string => tokenUrl('/events');

/** The renders that run longer than a moment, in the order they began. */
export const rendersQuery = queryOptions<Render[]>({ queryKey: ['renders'], queryFn: skipToken });

/** The preparations of data, the oldest first. */
export const preparationsQuery = queryOptions<Preparation[]>({
  queryKey: ['preparations'],
  queryFn: skipToken,
});

/**
 * The runs of fits that wait or are going, of all projects, and the last
 * that ended, the latest at the end.
 */
export const recentRunsQuery = queryOptions<Run[]>({
  queryKey: ['recent-runs'],
  queryFn: skipToken,
});
