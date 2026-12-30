// Saves the edits of a screen in the project.
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { leaveThen, openNew, reopen } from '@/entities/location/pageLocation';
import { pieceKey, useCreatePiece, useUpdatePiece } from '@/entities/piece/queries';
import { areSeveral, usersOf, type Reference } from '@/entities/project/links';
import { pieceNameOf } from '@/entities/project/names';
import { hasValues, type PieceId } from '@/entities/project/pieceKinds';
import { takenNames } from '@/entities/project/projectIndex';
import { projectChanged, projectQuery, useProject } from '@/entities/project/queries';
import { ANY, ApiError } from '@/shared/api/client';
import type { Piece, PieceContent } from '@/shared/api/contract';
import { freeName } from '@/shared/lib/freeName';
import { isSame } from '@/shared/lib/same';
import { handOver } from './handedOver';
import { askToOverwrite, sharedPiece, type SharedAnswer } from './questions';
import { useBase } from './useBase';

interface Save {
  has: PieceContent;
  to: SharedAnswer;
  // Return the edits made since the save started; null if there are none
  later: () => unknown;
}

// Save the edits of a piece.
//
// saved: The piece in the project; undefined until it is read.
// edited: Whether the user edited it.
//
// If the piece changed elsewhere since the edits started, the user chooses to overwrite it, or to
// open it again without the edits.
//
// If several others use the piece, the user first chooses to change it for all of them, or to save
// a new piece (see SharedPieceDialog). The screen of the new piece then opens, with the edits made
// during the save.
export function useSavePiece(
  project: string,
  { folder, name }: PieceId,
  saved: Piece | undefined,
  edited: boolean,
) {
  const info = useProject(project).data;
  const client = useQueryClient();
  const update = useUpdatePiece(project);
  const create = useCreatePiece(project);
  const baseRef = useBase(saved, edited);
  const params: Reference[] = hasValues(folder) ? [{ folder: 'params', name }] : [];

  // Read the piece again, in case a program changed the file and the server did not notice. If the
  // file is gone, its old content must not be shown.
  const key = pieceKey(project, folder, name);
  const readAgain = () =>
    Promise.all([projectChanged(client, project), client.invalidateQueries({ queryKey: key })]);
  const forget = () => {
    client.removeQueries({ queryKey: key });
    return projectChanged(client, project);
  };

  // Ask where to save the edits; null if the user cancels.
  //
  // isChanged: Whether the edits change the options of the piece. If not, they change only the
  // values of its parameters.
  const ask = async (isChanged = true): Promise<SharedAnswer | null> => {
    const users = usersOf([{ folder, name }, ...params], info?.links ?? []);
    if (!edited || !areSeveral(users)) return 'all';
    // The runs of a fit can have different fitters and different start values.
    return sharedPiece.ask({ folder, name, users, locksRuns: isChanged && folder !== 'fitters' });
  };

  const saveHere = async (has: PieceContent) => {
    const write = (basedOn: string) => update.mutateAsync({ folder, name, ...has, basedOn });
    // The piece is always read before it is edited, so ANY is never used here.
    const written = await write(baseRef.current ?? ANY).catch(async (error: unknown) => {
      const why = error instanceof ApiError ? error.info.type : null;
      if (why !== 'changed' && why !== 'not-found') throw error;
      // If the whole project is gone, this fails and says so.
      if (why === 'not-found') await client.fetchQuery({ ...projectQuery(project), staleTime: 0 });
      await askToOverwrite(async () => {
        await (why === 'changed' ? readAgain() : forget());
        reopen();
      });
      return why === 'changed' ? write(ANY) : create.mutateAsync({ folder, name, ...has });
    });
    baseRef.current = written.revision;
  };
  const saveAsNew = async (has: PieceContent, later: () => unknown) => {
    const piece = { folder, name: freeName(pieceNameOf(name), takenNames(info, folder)) };
    await create.mutateAsync({ ...piece, ...has });
    leaveThen(() => {
      const edited = later();
      if (edited !== null) handOver({ project, piece, edited });
      openNew(piece);
    }, true);
  };
  const saving = useMutation({
    mutationFn: ({ has, to, later }: Save) =>
      to === 'new' ? saveAsNew(has, later) : saveHere(has),
  });

  // Save the edits at the place that the user chose. Return whether this piece has them now.
  const write = async (save: Save): Promise<boolean> => {
    await saving.mutateAsync(save);
    return save.to === 'all';
  };
  return {
    ask,
    write,
    save: async (has: PieceContent, later: () => unknown): Promise<boolean> => {
      const to = await ask(!isSame(has.content, saved?.content));
      return to !== null && write({ has, to, later });
    },
    isPending: saving.isPending,
    error: saving.error,
  };
}
