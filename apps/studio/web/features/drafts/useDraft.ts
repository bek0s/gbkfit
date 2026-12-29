// A draft of a block of the project: what a screen edits of it (its options;
// of a galaxy or a lens, also the values of its parameters, which are in the
// params block of its name), as saved and as edited, with a history.
import { useMemo } from 'react';
import { isObject, type Options } from '@/entities/library/schema';
import type { Block } from '@/entities/project/blockKinds';
import { useBlockPath, useOptionalPiece, usePiece, useProject } from '@/shared/api/queries';
import { isSame } from '@/shared/lib/same';
import { useUnsaved } from '@/shared/lib/unsaved';
import { useHistory, type Edits } from './useHistory';
import type { SavedBlocks } from './useSaveBlocks';

// What is edited of a block, by what its files have
export interface DraftForm<T> {
  // Whether the values of its parameters are edited with it
  hasValues: boolean;
  read: (options: Options, params: Options | undefined) => T;
  // The contents of the block, and of its params block (undefined: it has
  // none, nor gets one), as its file has it
  write: (value: T, params: Options | undefined) => [Options, Options?];
}

export interface Draft<T> extends Edits<T> {
  project: string;
  // What has it, each with its contents as saved
  blocks: SavedBlocks;
  // What it is as saved (undefined: not read)
  saved: T | undefined;
  // The contents of the blocks, of a value
  write: (value: T) => [Options, Options?];
  // Whether it has edits not saved
  isEdited: boolean;
  // Whether all of it is read, and why it could not be
  isRead: boolean;
  error: Error | null;
}

export function useDraft<T>(
  project: string,
  { folder, name }: Block,
  form: DraftForm<T>,
): Draft<T> {
  const block = usePiece(useBlockPath(project, folder, name));
  // (its params block, if the project has one; made as it is saved)
  const named = useProject(project).data?.pieces.params;
  const params = useOptionalPiece(
    useBlockPath(project, 'params', name),
    form.hasValues ? named?.includes(name) : false,
  );
  const options = isObject(block.data) ? block.data : undefined;
  const values = isObject(params.data) ? params.data : undefined;
  const saved = useMemo(() => options && form.read(options, values), [options, values, form]);
  const edits = useHistory(saved);
  const { value, isAsSaved, filled } = edits;
  const isEdited = useMemo(() => {
    if (isAsSaved || value === undefined || saved === undefined) return false;
    const isAs = (other: T) => isSame(form.write(value, values), form.write(other, values));
    return !isAs(saved) && (filled === null || !isAs(filled));
  }, [form, value, saved, values, isAsSaved, filled]);
  useUnsaved(isEdited);
  return {
    ...edits,
    project,
    blocks: [
      { folder, name, saved: options },
      ...(form.hasValues ? [{ folder: 'params', name, saved: values }] : []),
    ],
    saved,
    write: (value) => form.write(value, values),
    isEdited,
    // (not with a params block that cannot be read: its values are not the
    // defaults)
    isRead: saved !== undefined && !params.isPending && !params.error,
    error: block.error ?? params.error,
  };
}
