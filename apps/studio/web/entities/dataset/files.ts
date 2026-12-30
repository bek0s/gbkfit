// The data files of the workspace: their descriptions and headers, and the changes of the files of
// a project.
import { queryOptions, skipToken, useMutation, useQueries, useQuery } from '@tanstack/react-query';
import { useRef } from 'react';
import { call, upload } from '@/shared/api/client';
import type { DataFile, Reading } from '@/shared/api/contract';

// The next element of a key is the path of the file in the workspace
export const dataFilesKey = ['data-file'] as const;
export const dataHeadersKey = ['data-header'] as const;

// A folder of the workspace. It is read again each time it is opened, because other programs also
// write files.
export function useFolder(folder: string) {
  return useQuery({
    queryKey: ['folder', folder],
    staleTime: 0,
    queryFn: () => call('get', '/folders/{path}', { path: { path: folder } }),
  });
}

// Read a file as its headers say
const AS_IT_SAYS: Reading = { spectral: {} };

// A reading as a text for a key of the cache. An option that is null is left out, because it means
// the same.
const given = (reading: Reading) =>
  JSON.stringify(reading, (_, value: unknown) => value ?? undefined);

// The description of a file with a reading. Nothing is read if the file is null.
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

// The description of a data file with a reading. While another reading of the same file is loaded,
// the previous description stays.
export function useDataFile(file: string | null, reading = AS_IT_SAYS) {
  return useQuery({
    ...dataFileQuery(file, reading),
    placeholderData: (previous) => (previous?.file === file ? previous : undefined),
  });
}

// What is known of a file: its description, or the reason why there is none. Both are undefined
// while the file is read. `current` says whether this belongs to the requested reading.
export interface DescribedFile {
  file?: DataFile;
  error?: string;
  current: boolean;
}

// The descriptions of several files, as a function of the file and the reading. While a file is
// read in another way, e.g. with another rest wavelength, its last description stays but is not
// current. The screen keeps showing it, but its problems are ignored, because they concern the old
// options.
export function useDataFiles(
  files: { file: string; reading?: Reading }[],
): (file: string, reading?: Reading) => DescribedFile {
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

// The header of an array of a file, unchanged. `array` is the index of the array. Nothing is read
// if the file is null.
export function useDataHeader(file: string | null, array: number) {
  return useQuery({
    queryKey: [...dataHeadersKey, file, array],
    queryFn:
      file === null
        ? skipToken
        : () => call('get', '/data-headers/{file}', { path: { file }, query: { array } }),
  });
}

// Copy a file into a project. `from` is the path of a file in the workspace, or a file of this
// computer, whose sent fraction is reported by `onSent`. The call resolves to the path of the copy.
export function useCopyDataFile(project: string, onSent: (fraction: number) => void) {
  return useMutation({
    mutationFn: async (from: string | File) => {
      const { file } =
        typeof from === 'string'
          ? await call('post', '/data-files', { body: { project, file: from } })
          : await upload(
              '/uploads/{name}',
              { path: { name: from.name }, query: { project }, body: from },
              onSent,
            );
      return file;
    },
  });
}

// Delete a file of a project. The server refuses this while a piece of the project names the file.
export function useDeleteDataFile() {
  return useMutation({
    mutationFn: async (file: string) => {
      await call('delete', '/data-files/{file}', { path: { file } });
    },
  });
}
