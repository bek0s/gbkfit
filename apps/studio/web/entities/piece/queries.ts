// What the page reads of the blocks of projects (their pieces and setups) and
// changes of them (see also renewal/renew.ts: what a change makes old).
import { useMutation, useQueries, useQuery, useQueryClient } from '@tanstack/react-query';
import { useMemo } from 'react';
import { hasValues } from '@/entities/project/blockKinds';
import type { PieceFolder } from '@/entities/project/projectIndex';
import { projectChanged } from '@/entities/project/queries';
import { ANY, call } from '@/shared/api/client';
import type { Options, Piece, PieceContent, PieceRef } from '@/shared/api/contract';
import { listedPieces, type ListedPiece } from './listed';

/** Of a piece of a project, or of all of them. */
export const pieceKey = (project: string, ...of: [] | [PieceFolder, string | null]) =>
  ['piece', project, ...of] as const;

/** Of those of a folder of a project, read together, or of each folder. */
export const piecesKey = (project: string, ...of: [] | [PieceFolder]) =>
  ['pieces', project, ...of] as const;

// A block of a project by its folder and name (null: none): its options, and
// of a galaxy or a lens the values of its parameters
export function usePiece(project: string, folder: PieceFolder, name: string | null) {
  return useQuery(pieceQuery(project, folder, name));
}

// Blocks of a folder of a project (as usePiece), in the order of the names
// given (undefined until read)
export function usePieces(
  project: string,
  folder: PieceFolder,
  names: (string | null)[],
): (Piece | undefined)[] {
  const asked = [...new Set(names.filter((name) => name !== null))];
  const read = useQueries({ queries: asked.map((name) => pieceQuery(project, folder, name)) });
  return names.map((name) => (name === null ? undefined : read[asked.indexOf(name)].data));
}

export function pieceQuery(project: string, folder: PieceFolder, name: string | null) {
  return {
    queryKey: pieceKey(project, folder, name),
    enabled: name !== null,
    queryFn: () =>
      call('get', '/pieces/{folder}/{name}', {
        path: { folder, name: name ?? '' },
        query: { project },
      }),
  };
}

// The blocks of a folder of a project, read together: each by its name
export function usePiecesOf(project: string, folder: PieceFolder): (name: string) => ListedPiece {
  const { data, error } = useQuery({
    queryKey: piecesKey(project, folder),
    queryFn: async ({ client, signal }) => {
      const pieces = await call('get', '/pieces', { query: { project, folder }, signal });
      // The screen of each opens with what is known of it
      for (const piece of pieces.filter((each) => 'content' in each))
        client.setQueryData<Piece>(
          pieceKey(project, folder, piece.name),
          (known) => known ?? piece,
        );
      return pieces;
    },
  });
  return useMemo(() => listedPieces(data, error), [data, error]);
}

// The text of a piece of options, as a project writes it (YAML, block style)
export function usePieceText() {
  return useMutation({
    mutationFn: async (content: Options) => {
      const { text } = await call('post', '/piece-text', { body: { content } });
      return text;
    },
  });
}

// Make a block of a project: of its options and the values of its parameters
// (none given: {}), or from the template of its folder
export function useCreateBlock(project: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: ({
      folder,
      name,
      content,
      values = null,
    }: PieceRef & { content?: Options; values?: Options | null }) =>
      call('post', '/pieces', {
        body: content
          ? {
              kind: 'content',
              project,
              folder,
              name,
              content,
              values: hasValues(folder) ? (values ?? {}) : null,
            }
          : { kind: 'template', project, folder, name },
      }),
    onSuccess: (piece) => {
      client.setQueryData(pieceKey(project, piece.folder, piece.name), piece);
      return projectChanged(client, project);
    },
  });
}

// Copy a block of a project under a new name; resolves to the copy, once the
// project has it
export function useCopyBlock(project: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: ({ folder, name }: PieceRef) =>
      call('post', '/pieces', { body: { kind: 'copy', project, folder, source: name } }),
    onSuccess: () => projectChanged(client, project),
  });
}

// Write a block of a project: the change of the one of a revision, or of
// whatever it is now (ANY); resolves to it as written
export function useUpdateBlock(project: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: ({
      folder,
      name,
      content,
      values,
      basedOn,
    }: PieceRef & PieceContent & { basedOn: string }) =>
      call('put', '/pieces/{folder}/{name}', {
        path: { folder, name },
        query: { project },
        body: { content, values },
        basedOn,
      }),
    onSuccess: (piece) => {
      client.setQueryData(pieceKey(project, piece.folder, piece.name), piece);
      void projectChanged(client, project);
    },
  });
}

// Rename a block of a project, whatever it is now, and the blocks that name
// it with it; resolves once the project has it by its new name
export function useRenameBlock(project: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: ({ folder, name, to }: PieceRef & { to: string }) =>
      call('patch', '/pieces/{folder}/{name}', {
        path: { folder, name },
        query: { project },
        body: { name: to },
        basedOn: ANY,
      }),
    onSuccess: (piece) => {
      client.setQueryData(pieceKey(project, piece.folder, piece.name), piece);
      return projectChanged(client, project);
    },
  });
}

// Delete a block of a project, whatever it is now; a fit with its runs, or
// without them
export function useDeleteBlock(project: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: async ({ folder, name, withRuns }: PieceRef & { withRuns: boolean }) => {
      await call('delete', '/pieces/{folder}/{name}', {
        path: { folder, name },
        query: { project, with_runs: withRuns },
        basedOn: ANY,
      });
    },
    onSuccess: () => projectChanged(client, project),
  });
}
