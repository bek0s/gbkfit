// The files of data of the workspace: what the server says of them, and what
// is done with those of a project.
import { skipToken, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { call } from '@/shared/api/client';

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

// Copy a file of the workspace into a project; resolves to the copy
export function useImportDataFile(project: string) {
  return useMutation({
    mutationFn: async (path: string) => {
      const { file } = await call('post', '/data-files', { body: { project, path } });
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
      void client.invalidateQueries({ queryKey: ['folder'] });
      void client.invalidateQueries({ queryKey: ['description'] });
      void client.invalidateQueries({ queryKey: ['preparation'] });
    },
  });
}
