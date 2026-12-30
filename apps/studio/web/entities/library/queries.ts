// What the library and the server's machine have to offer.
import { queryOptions, skipToken, useQuery } from '@tanstack/react-query';
import { call } from '@/shared/api/client';
import type { paths } from '@/shared/api/contract';
import type { Defs } from './schema';

const libraryQuery = queryOptions({
  queryKey: ['library'],
  queryFn: () => call('get', '/library'),
});

// The contents of the library: the options of the pieces, the types of components, the fitters and
// the folders of a project (see the server's /library)
export function useLibrary() {
  return useQuery(libraryQuery);
}

// The definitions in the library's schema of all options, from which the forms and the titles are
// made; undefined until they are read
export function useDefs(): Defs | undefined {
  return useLibrary().data?.options_schema.$defs as Defs | undefined;
}

type LinesAsked = paths['/lines']['get']['parameters']['query'];

// The emission lines of the catalogue (see the server's /lines), with their rest wavelengths in a
// unit, and with their velocities relative to one rest wavelength. null asks for nothing.
export function useLines(asked: LinesAsked | null = {}) {
  return useQuery({
    queryKey: ['lines', asked],
    queryFn: asked === null ? skipToken : () => call('get', '/lines', { query: asked }),
  });
}

// The devices that can evaluate models. They are asked for again from time to time, because their
// free memory changes.
export function useDevices() {
  return useQuery({
    queryKey: ['devices'],
    refetchInterval: 15_000,
    queryFn: () => call('get', '/devices'),
  });
}
