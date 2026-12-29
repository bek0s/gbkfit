// The files of data of the workspace: what the server says of them, and what
// is done with those of a project.
import {
  queryOptions,
  skipToken,
  useMutation,
  useQueries,
  useQuery,
  useQueryClient,
  type QueryClient,
} from '@tanstack/react-query';
import { useRef } from 'react';
import { call, upload } from '@/shared/api/client';
import type { DataFile, Reading } from '@/shared/api/contract';

const foldersKey = ['folder'];

// A folder of the workspace, asked for again each time it is opened (files come
// to it from outside the page)
export function useFolder(folder: string) {
  return useQuery({
    queryKey: [...foldersKey, folder],
    staleTime: 0,
    queryFn: () => call('get', '/folders/{folder}', { path: { folder } }),
  });
}

const dataFilesKey = ['data-file'];

// The reading of a file as its headers say
const AS_IT_SAYS: Reading = { spectral: {} };

// What a reading gives, for the keys: what is null of it is as if left out
const given = (reading: Reading) =>
  JSON.stringify(reading, (_, value: unknown) => value ?? undefined);

// The description of a file (null: of none), read so
const dataFileQuery = (file: string | null, reading: Reading) =>
  queryOptions({
    queryKey: [...dataFilesKey, file, given(reading)],
    queryFn:
      file === null
        ? skipToken
        : () =>
            call('post', '/descriptions/data-file', {
              body: { file, reading, stated: [] },
            }),
  });

// A file of data as its headers describe it, read so. The description of a
// file stays while it is read another way; never that of another file
export function useDataFile(file: string | null, reading = AS_IT_SAYS) {
  return useQuery({
    ...dataFileQuery(file, reading),
    placeholderData: (previous) => (previous?.file === file ? previous : undefined),
  });
}

// What is known of a file: its description (undefined: not read yet), or why
// there is none, and whether that is of the reading asked for
export interface Described {
  file?: DataFile;
  error?: string;
  current: boolean;
}

// Several files, each read so, as a lookup by both. While a file is read
// another way (e.g. with another rest), its last description stays, not
// current: what shows it stays, and nothing judges it (e.g. its problems are
// of what was given before).
export function useDataFiles(
  files: { file: string; reading?: Reading }[],
): (file: string, reading?: Reading) => Described {
  const keyOf = (file: string, reading: Reading) => JSON.stringify([file, given(reading)]);
  const unique = new Map(
    files.map(({ file, reading = AS_IT_SAYS }) => [keyOf(file, reading), { file, reading }]),
  );
  const results = useQueries({
    queries: [...unique.values()].map(({ file, reading }) => dataFileQuery(file, reading)),
  });
  const last = useRef(new Map<string, DataFile>());
  for (const { data } of results) if (data) last.current.set(data.file, data);
  const byKey = new Map([...unique.keys()].map((key, i) => [key, results[i]]));
  return (file, reading = AS_IT_SAYS) => {
    const result = byKey.get(keyOf(file, reading));
    return {
      file: result?.data ?? last.current.get(file),
      error: result?.error?.message,
      current: result?.data !== undefined,
    };
  };
}

// Files of data were written or are gone: they are described anew
export const dataFilesChanged = (client: QueryClient): Promise<void> =>
  client.invalidateQueries({ queryKey: dataFilesKey });

// The header of an array (by its index) of a file, as it is there (null: none
// is asked for)
export function useDataHeader(file: string | null, array: number) {
  return useQuery({
    queryKey: ['data-header', file, array],
    queryFn:
      file === null
        ? skipToken
        : () => call('get', '/data-headers/{file}', { path: { file }, query: { array } }),
  });
}

// Copy a file into a project: one of the workspace, by its path, or one of this computer, of
// which onSent hears the fraction sent; resolves to the copy
export function useCopyDataFile(project: string, onSent: (fraction: number) => void) {
  return useMutation({
    mutationFn: async (from: string | File) => {
      const { file } =
        typeof from === 'string'
          ? await call('post', '/data-files', { body: { project, path: from } })
          : await upload(
              '/uploads/{name}',
              { path: { name: from.name }, query: { project }, body: from },
              onSent,
            );
      return file;
    },
  });
}

// Delete a file of a project (refused while the project names it)
export function useDeleteDataFile() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: async (file: string) => {
      await call('delete', '/data-files/{file}', { path: { file } });
    },
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: foldersKey });
      void dataFilesChanged(client);
    },
  });
}
