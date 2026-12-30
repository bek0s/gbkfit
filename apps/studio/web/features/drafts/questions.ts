// The questions that a save asks (see useSavePiece and useSaveNotes). Each has a dialog (see
// DraftQuestions).
import type { Reference } from '@/entities/project/links';
import type { PieceId } from '@/entities/project/pieceKinds';
import { createQuestion } from '@/shared/lib/question';

// Asked if the file changed elsewhere since the edits started
export const changedElsewhere = createQuestion<null, 'reload' | 'overwrite'>();

// Ask whether to overwrite a file that changed elsewhere.
//
// If the user chooses to overwrite, the promise resolves. Otherwise it is rejected, and the edits
// are not saved. If the user chooses to load the file, `reload` runs first.
export async function askToOverwrite(reload: () => Promise<void>): Promise<void> {
  const answer = await changedElsewhere.ask(null);
  if (answer === 'reload') await reload();
  if (answer !== 'overwrite') throw new Error('Not saved: changed elsewhere');
}

// A piece that is about to be saved, and the pieces that use it.
//
// locksRuns: Whether the save changes the data or the model of fits. A fit that has results then
// cannot run again.
export interface SharedPiece extends PieceId {
  users: Reference[];
  locksRuns: boolean;
}

// Save the piece for all its users, or save the edits as a new piece
export type SharedAnswer = 'all' | 'new';

// Asked if several pieces use the piece that is saved
export const sharedPiece = createQuestion<SharedPiece, SharedAnswer>();
