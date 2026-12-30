// Saves the notes of a project.
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { reopen } from '@/entities/location/pageLocation';
import { notesKey, useWriteNotes } from '@/entities/project/queries';
import { ANY, ApiError } from '@/shared/api/client';
import type { Notes } from '@/shared/api/contract';
import { askToOverwrite } from './questions';
import { useBase } from './useBase';

// saved: The notes in the project; undefined until they are read.
//
// If the notes changed elsewhere since the edits started, the user is asked first, as for a piece
// (see useSavePiece).
export function useSaveNotes(project: string, saved: Notes | undefined, isEdited: boolean) {
  const client = useQueryClient();
  const { mutateAsync: write } = useWriteNotes(project);
  const baseRef = useBase(saved, isEdited);
  return useMutation({
    mutationFn: async (text: string) => {
      // The notes are always read before they are edited, so ANY is never used here.
      const basedOn = baseRef.current ?? ANY;
      const written = await write({ text, basedOn }).catch(async (error: unknown) => {
        if (!(error instanceof ApiError) || error.info.type !== 'changed') throw error;
        await askToOverwrite(async () => {
          await client.invalidateQueries({ queryKey: notesKey(project) });
          reopen();
        });
        return write({ text, basedOn: ANY });
      });
      baseRef.current = written.revision;
    },
  });
}
