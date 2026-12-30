// A piece of the project whose options are all that its screen edits.
import { useDefs, useLibrary } from '@/entities/library/queries';
import type { Defs } from '@/entities/library/schema';
import type { ScreenFolder } from '@/entities/project/pieceKinds';
import { usePiecePath, useProject } from '@/entities/project/queries';
import type { Options } from '@/shared/lib/options';
import { useDraft, type DraftForm } from './useDraft';
import { useSaving, type Saving } from './useSaving';

export interface EditedPiece extends Saving {
  path: string;
  // The options as edited (as saved until edited; undefined: not read)
  options: Options | undefined;
  error: Error | null;
  // Change them: to others, or to a change of those shown
  set: (options: Options) => void;
  edit: (change: (options: Options) => Options) => void;
  // Fill in what follows from them: saved with them, but not an edit (none
  // to undo, nor to save)
  fill: (change: (options: Options) => Options) => void;
  // The schema of the library, and the pieces of the project by folder
  defs: Defs | undefined;
  pieces: Record<string, string[]>;
}

const OPTIONS: DraftForm<Options> = {
  read: ({ content }) => content,
  write: (options) => ({ content: options, values: null }),
};

export function useEditedPiece(project: string, folder: ScreenFolder, name: string): EditedPiece {
  const draft = useDraft(project, { folder, name }, OPTIONS);
  const library = useLibrary();
  const defs = useDefs();
  return {
    ...useSaving(draft),
    path: usePiecePath(project, folder, name),
    options: draft.value,
    error: draft.error ?? library.error,
    set: (options) => draft.edit(() => options),
    edit: draft.edit,
    fill: draft.fill,
    defs,
    pieces: useProject(project).data?.names ?? {},
  };
}
