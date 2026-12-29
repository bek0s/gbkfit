// The saving of the notes of a project.
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { reopen } from '@/entities/project/place';
import { useWriteNotes } from '@/entities/project/queries';
import { notesKey } from '@/entities/project/renew';
import { ANY, ApiError } from '@/shared/api/client';
import type { Notes } from '@/shared/api/contract';
import { askToOverwrite } from './questions';
import { useBase } from './useBase';

// The saving of the notes as edited (saved: as they are saved; undefined: not
// read). If they are not as they were when the edits started, the user is
// asked first, as of a block (see useSaveBlock).
export function useSaveNotes(project: string, saved: Notes | undefined, isEdited: boolean) {
  const client = useQueryClient();
  const { mutateAsync: write } = useWriteNotes(project);
  const baseRef = useBase(saved, isEdited);
  return useMutation({
    mutationFn: async (text: string) => {
      // (they are read before they are edited)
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
