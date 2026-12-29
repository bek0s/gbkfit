// What the events of the server keep as it is now (see app/stream.ts): it is
// read where it is shown, and never asked for.
import { queryOptions, skipToken } from '@tanstack/react-query';
import type { Preparation, Render } from './contract';

/** The renders that run longer than a moment, in the order they began. */
export const rendersQuery = queryOptions<Render[]>({ queryKey: ['renders'], queryFn: skipToken });

/** The preparations of data, the oldest first. */
export const preparationsQuery = queryOptions<Preparation[]>({
  queryKey: ['preparations'],
  queryFn: skipToken,
});
