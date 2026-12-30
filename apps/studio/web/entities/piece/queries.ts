// The calls that read and change the pieces of a project. renewal/renew.ts says what must be read
// again after a change.
import { useMutation, useQueries, useQuery, useQueryClient } from '@tanstack/react-query';
import { useMemo } from 'react';
import { hasValues } from '@/entities/project/pieceKinds';
import { projectChanged } from '@/entities/project/queries';
import { ANY, call } from '@/shared/api/client';
import type { Options, Piece, PieceContent, PieceFolder, PieceRef } from '@/shared/api/contract';
import { listedPieces, type ListedPiece } from './listed';

/** The key of a piece of a project, or of all its pieces that are read one by one. */
export const pieceKey = (project: string, ...of: [] | [PieceFolder, string | null]) =>
  ['piece', project, ...of] as const;

/** The key of the pieces of a folder that are read together, or of those of all folders. */
export const piecesKey = (project: string, ...of: [] | [PieceFolder]) =>
  ['pieces', project, ...of] as const;

// A piece of a project by its folder and its name: its options, and for a galaxy or a lens the
// values of its parameters. Nothing is read if the name is null.
export function usePiece(project: string, folder: PieceFolder, name: string | null) {
  return useQuery(pieceQuery(project, folder, name));
}

// Several pieces of a folder, in the order of the names. A piece is undefined until it is read.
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

// All pieces of a folder, read in one call. The result gives a piece by its name.
export function usePiecesOf(project: string, folder: PieceFolder): (name: string) => ListedPiece {
  const { data, error } = useQuery({
    queryKey: piecesKey(project, folder),
    queryFn: async ({ client, signal }) => {
      const pieces = await call('get', '/pieces', { query: { project, folder }, signal });
      // The screen of a piece can then open with what is already known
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

// The text of the options of a piece, as it is written to the file of the project (YAML)
export function usePieceText() {
  return useMutation({
    mutationFn: async (content: Options) => {
      const { text } = await call('post', '/piece-text', { body: { content } });
      return text;
    },
  });
}

// Create a piece from its options and the values of its parameters, or, without options, from the
// template of its folder
export function useCreatePiece(project: string) {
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

// Copy a piece under a new name. The call resolves to the copy when the project has it.
export function useCopyPiece(project: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: ({ folder, name }: PieceRef) =>
      call('post', '/pieces', { body: { kind: 'copy', project, folder, source: name } }),
    onSuccess: () => projectChanged(client, project),
  });
}

// Save a piece. `basedOn` is the revision that the user has edited, or ANY to replace whatever is
// there. The call resolves to the saved piece.
export function useUpdatePiece(project: string) {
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

// Rename a piece, and change its name in the pieces that use it. The call resolves when the project
// has the new name.
export function useRenamePiece(project: string) {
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

// Delete a piece. A fit can be deleted with its runs or without them.
export function useDeletePiece(project: string) {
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
