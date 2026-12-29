// What is asked as the edits of a block are saved (see useSaveBlocks), each
// by a dialog (see SaveQuestions).
import type { Block } from '@/entities/project/blockKinds';
import type { Reference } from '@/entities/project/links';
import { createQuestion } from '@/shared/lib/question';

// What to do with edits whose block changed elsewhere since they started
export const changedElsewhere = createQuestion<null, 'reload' | 'overwrite'>();

// A block that is saved, what uses it, and whether the save changes the data
// or the model of their fits, which those with results then cannot run
// again
export interface SharedBlock extends Block {
  users: Reference[];
  locksRuns: boolean;
}

// (in all that use it, or as a new block)
export type SharedAnswer = 'all' | 'new';

// Where to save the edits of a block that several others use
export const sharedBlock = createQuestion<SharedBlock, SharedAnswer>();
