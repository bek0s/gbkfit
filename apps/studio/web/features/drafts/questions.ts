// What is asked as edits are saved (see useSavePiece, useSaveNotes), each by
// a dialog (see DraftQuestions).
import type { Reference } from '@/entities/project/links';
import type { PieceId } from '@/entities/project/pieceKinds';
import { createQuestion } from '@/shared/lib/question';

// What to do with edits of what changed elsewhere since they started
export const changedElsewhere = createQuestion<null, 'reload' | 'overwrite'>();

// Ask so, of edits that are not saved for it: it resolves if they are to be
// written over what is there now; if not, it throws, once that is read again
// (reload) if the user wants it in their place
export async function askToOverwrite(reload: () => Promise<void>): Promise<void> {
  const answer = await changedElsewhere.ask(null);
  if (answer === 'reload') await reload();
  if (answer !== 'overwrite') throw new Error('Not saved: changed elsewhere');
}

// A piece that is saved, what uses it, and whether the save changes the data
// or the model of their fits, which those with results then cannot run
// again
export interface SharedPiece extends PieceId {
  users: Reference[];
  locksRuns: boolean;
}

// (in all that use it, or as a new piece)
export type SharedAnswer = 'all' | 'new';

// Where to save the edits of a piece that several others use
export const sharedPiece = createQuestion<SharedPiece, SharedAnswer>();
