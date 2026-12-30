// A block of the project whose options are all that its screen edits.
import { useDefs, useLibrary } from '@/entities/library/queries';
import type { Defs } from '@/entities/library/schema';
import type { BlockFolder } from '@/entities/project/blockKinds';
import { useBlockPath, useProject } from '@/entities/project/queries';
import type { Options } from '@/shared/lib/options';
import { useDraft, type DraftForm } from './useDraft';
import { useSaving, type Saving } from './useSaving';

export interface EditedBlock extends Saving {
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
  // The schema of the library, and the blocks of the project by folder
  defs: Defs | undefined;
  blocks: Record<string, string[]>;
}

const OPTIONS: DraftForm<Options> = {
  read: ({ content }) => content,
  write: (options) => ({ content: options, values: null }),
};

export function useEditedBlock(project: string, folder: BlockFolder, name: string): EditedBlock {
  const draft = useDraft(project, { folder, name }, OPTIONS);
  const library = useLibrary();
  const defs = useDefs();
  return {
    ...useSaving(draft),
    path: useBlockPath(project, folder, name),
    options: draft.value,
    error: draft.error ?? library.error,
    set: (options) => draft.edit(() => options),
    edit: draft.edit,
    fill: draft.fill,
    defs,
    blocks: useProject(project).data?.names ?? {},
  };
}
