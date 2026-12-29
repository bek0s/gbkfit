// What the page reads of the blocks of projects (their pieces and setups) and
// changes of them, with their keys in its cache.
import {
  useMutation,
  useQueries,
  useQuery,
  useQueryClient,
  type QueryClient,
} from '@tanstack/react-query';
import { blockPath, projectQuery } from '@/entities/project/queries';
import { call } from '@/shared/api/client';
import type { ProjectInfo } from '@/shared/api/contract';
import { keyed, keys } from '@/shared/api/queries';

// A block of a project (a piece): its options
export function usePiece(path: string | null) {
  return useQuery(pieceQuery(path));
}

// Pieces of the workspace (as usePiece), in their order (undefined until
// read; none of a path not given)
export function usePieces(paths: (string | null)[]) {
  return useQueries({ queries: keyed(paths.map(pieceQuery)) }).map((result) => result.data);
}

// A piece that a project may not have (e.g. the params block of the same
// name as a galaxy): asked for only if the project has it (exists;
// undefined: not known yet), so that a missing one is no error
export function useOptionalPiece(path: string, exists: boolean | undefined) {
  const piece = useQuery({ ...pieceQuery(exists === true ? path : null), retry: false });
  return {
    data: exists ? piece.data : undefined,
    isPending: exists === undefined || (exists && piece.isPending),
    error: exists ? piece.error : null,
  };
}

// The query of a piece (none: of no path)
function pieceQuery(path: string | null) {
  return {
    queryKey: keys.piece(path ?? ''),
    enabled: path !== null,
    queryFn: () => call('get', '/pieces/{path}', { path: { path: path ?? '' } }),
  };
}

// Read blocks of a project again, as their files are now: the path and the
// content of each, in their order (no content: the project has none)
export function useReadBlocks(project: string) {
  const client = useQueryClient();
  return async (blocks: { folder: string; name: string }[]) => {
    const info = await client.fetchQuery({ ...projectQuery(project), staleTime: 0 });
    return Promise.all(
      blocks.map(async ({ folder, name }) => {
        const path = blockPath(project, info, folder, name);
        const there = info.pieces[folder]?.includes(name);
        return {
          path,
          content: there
            ? await client.fetchQuery({ ...pieceQuery(path), staleTime: 0 })
            : undefined,
        };
      }),
    );
  };
}

// The blocks of a project that name one of its blocks (by its path): their
// folders and names
export function useReferences(path: string | null) {
  return useQuery({
    queryKey: ['references', path ?? ''],
    enabled: path !== null,
    queryFn: () => call('get', '/references/{path}', { path: { path: path ?? '' } }),
  });
}

// The text of a piece of a project of a content, as the project writes it
// (YAML, block style)
export function usePieceText() {
  return useMutation({
    mutationFn: async (content: Record<string, unknown>) => {
      return call('post', '/piece-text', { body: { content } });
    },
  });
}

// Make a block of a project: with its content (its options), or from the
// template of its folder
export function useCreateBlock(project: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: ({
      folder,
      name,
      content,
    }: {
      folder: string;
      name: string;
      content?: Record<string, unknown>;
    }) => call('post', '/pieces', { body: { project, folder, name, content } }),
    onSuccess: (path, { content }) => {
      // (as made, until read: e.g. as its screen shows it)
      if (content) client.setQueryData(keys.piece(path), content);
      renewSetups(client, path);
      return client.invalidateQueries({ queryKey: keys.project(project) });
    },
  });
}

// Copy a block of a project (by its path) under a new name (see the
// server's /copies); resolves to the copy, once the project has it
export function useCopyBlock(project: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (path: string) => call('post', '/copies', { body: { path } }),
    onSuccess: () => client.invalidateQueries({ queryKey: keys.project(project) }),
  });
}

// Write the options of a block of a project (by its path)
export function useUpdateBlock() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: async ({ path, content }: { path: string; content: Record<string, unknown> }) => {
      await call('put', '/pieces/{path}', { path: { path }, body: content });
    },
    onSuccess: (_, { path, content }) => {
      // (as written, until read again: the screen shows no old options
      // in between)
      client.setQueryData(keys.piece(path), content);
      client.invalidateQueries({ queryKey: keys.piece(path) });
      renewSetups(client, path);
      // (its type and time, as its project says them; and what uses the
      // blocks that it names, or named)
      client.invalidateQueries({ queryKey: ['project'] });
      client.invalidateQueries({ queryKey: ['references'] });
    },
  });
}

// Rename a block of a project (by its path, its folder and its name), and
// the blocks that name it with it; resolves to its new path
export function useRenameBlock(project: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: ({ path, to }: { path: string; folder: string; from: string; to: string }) =>
      call('patch', '/pieces/{path}', { path: { path }, body: { name: to } }),
    onSuccess: (renamed, { path, folder, from, to }) => {
      // (the block is known by its new name at once, as it was by its old,
      // while the project is read again: what shows it neither shows its
      // old name again nor reads it again; so is the params block of a
      // galaxy or a lens, which the server renames with it)
      const info = client.getQueryData<ProjectInfo>(keys.project(project));
      const oldParams =
        info && VALUED.includes(folder) && info.pieces.params?.includes(from)
          ? blockPath(project, info, 'params', from)
          : null;
      const newParams = oldParams && renamedFile(oldParams, from, to);
      const moved = (oldPath: string, newPath: string) => {
        const piece = client.getQueryData(keys.piece(oldPath));
        if (piece !== undefined) client.setQueryData(keys.piece(newPath), piece);
      };
      moved(path, renamed);
      if (oldParams && newParams) moved(oldParams, newParams);
      client.setQueryData<ProjectInfo>(keys.project(project), (info) => {
        const named = info && withRenamed(info, folder, from, to, renamed);
        return named && newParams ? withRenamed(named, 'params', from, to, newParams) : named;
      });
      client.invalidateQueries({ queryKey: keys.project(project) });
      // (but of their old paths, which name nothing now, and of runs, which
      // stay as they ran)
      const gone = [path, oldParams];
      const runs = project === '.' ? 'runs/' : `${project}/runs/`;
      const named = ({ queryKey: [, read] }: { queryKey: readonly unknown[] }) =>
        !gone.includes(read as string) && !String(read).startsWith(runs);
      client.invalidateQueries({ queryKey: ['piece'], predicate: named });
      client.invalidateQueries({ queryKey: ['references'], predicate: named });
    },
  });
}

// The folders of the blocks whose values the Studio keeps in the params
// block of their name (e.g. the galaxy disk in params/disk.yaml); the
// server renames and deletes that block with them
const VALUED = ['galaxies', 'lenses'];

// The file of a block renamed (from its file): of the same folder and
// format
function renamedFile(file: string, from: string, to: string): string {
  const format = file.slice(file.lastIndexOf('.'));
  return `${file.slice(0, -(from + format).length)}${to}${format}`;
}

// A project as it is once a block of a folder of it is renamed, as far as
// its lists say (its blocks, their files, types and times; the rest is as it
// is read again)
function withRenamed(
  info: ProjectInfo,
  folder: string,
  from: string,
  to: string,
  file: string,
): ProjectInfo {
  // (what a list of the folder, by name, says of the block, by its new name)
  const renamed = (byFolder: Record<string, Record<string, string>>) => {
    const { [from]: value, ...others } = byFolder[folder] ?? {};
    return value === undefined ? byFolder : { ...byFolder, [folder]: { ...others, [to]: value } };
  };
  return {
    ...info,
    pieces: {
      ...info.pieces,
      [folder]: (info.pieces[folder] ?? []).map((name) => (name === from ? to : name)),
    },
    files: renamed({ ...info.files, [folder]: { ...info.files?.[folder], [from]: file } }),
    types: renamed(info.types),
    modified: renamed(info.modified),
  };
}

// Delete a block of a project (by its path); a fit with its runs or without
// them
export function useDeleteBlock(project: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: async ({ path, runs }: { path: string; runs: boolean }) => {
      await call('delete', '/pieces/{path}', { path: { path }, query: { runs } });
    },
    onSuccess: (_, { path }) => {
      client.invalidateQueries({ queryKey: keys.project(project) });
      client.removeQueries({ queryKey: keys.piece(path) });
      renewSetups(client, path);
      // (but of the piece, which names nothing now)
      client.invalidateQueries({
        queryKey: ['references'],
        predicate: (query) => query.queryKey[1] !== path,
      });
    },
  });
}

// The setups described and evaluated anew, as a piece that they may name
// is written, made or deleted (by its path): their keys have their options
// alone, not those of their pieces. Those on the screen are asked again,
// the others forgotten, so that none shows the old values first. (A setup
// that is written itself has another key.)
function renewSetups(client: QueryClient, path: string) {
  for (const view of ['setup', 'setup-observed', 'setup-curves']) {
    const others = {
      queryKey: keys.view(view),
      predicate: (query: { queryKey: readonly unknown[] }) => query.queryKey[2] !== path,
    };
    client.removeQueries({ ...others, type: 'inactive' });
    void client.invalidateQueries(others);
  }
}
