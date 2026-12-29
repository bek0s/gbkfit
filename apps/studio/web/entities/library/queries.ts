// What the library and the machine of the server have to choose from.
import { queryOptions, skipToken, useQuery } from '@tanstack/react-query';
import { call } from '@/shared/api/client';
import type { paths } from '@/shared/api/contract';
import type { Defs } from './schema';

const libraryQuery = queryOptions({
  queryKey: ['library'],
  queryFn: () => call('get', '/library'),
});

// The options that the pieces take, the types of components, the kinds of
// fitters and the folders of the pieces (see the server's /library)
export function useLibrary() {
  return useQuery(libraryQuery);
}

// The definitions of the options of the library, which the forms and the
// titles of the pieces are made of (undefined: not read yet)
export function useDefs(): Defs | undefined {
  return useLibrary().data?.options_schema.$defs as Defs | undefined;
}

type LinesAsked = paths['/lines']['get']['parameters']['query'];

// The emission lines of the catalogue (see the server's /lines): their
// rests in the units asked for, and their velocities from a rest; null:
// do not ask
export function useLines(asked: LinesAsked | null = {}) {
  return useQuery({
    queryKey: ['lines', asked],
    queryFn: asked === null ? skipToken : () => call('get', '/lines', { query: asked }),
  });
}

// The devices of the machine of the server that evaluate models, asked
// again now and then for their free memory
export function useDevices() {
  return useQuery({
    queryKey: ['devices'],
    refetchInterval: 15_000,
    queryFn: () => call('get', '/devices'),
  });
}
