import { useState } from 'react';
import {
  newDraft,
  withItem,
  withItemEdited,
  withoutDatasetItem,
  type DatasetDraft,
} from '@/entities/dataset/draft';
import { EMPTY_ITEM, type FileArray, type DatasetItem } from '@/entities/dataset/item';
import type { DatasetKind } from '@/entities/dataset/kinds';
import type { PrepEdits } from '@/entities/dataset/prepEdits';
import type { Spectral } from '@/entities/dataset/spectralAxis';
import { useHistory } from '@/features/drafts/useHistory';
import { isSame } from '@/shared/lib/same';

// The draft of a dataset with its kind and its history. Each function changes the latest draft. A
// file whose copy takes a while is therefore added to the draft with all edits that were made in
// the meantime.
export interface DraftState {
  kind: DatasetKind;
  draft: DatasetDraft;
  // Starts a new draft if the kind is another one
  setKind: (kind: DatasetKind) => void;
  addItem: (key: string) => void;
  editItem: (key: string, edit: (item: DatasetItem) => DatasetItem) => void;
  removeItem: (key: string) => void;
  setSpectral: (changed: Partial<Spectral>) => void;
  setEdits: (changed: Partial<PrepEdits>) => void;
  setFootprint: (footprint: FileArray | undefined) => void;
  // Sets the spectral axis and the edits that were set for the files before (see useKeptOver). This
  // is not a step of the history.
  keepOver: (said: Pick<DatasetDraft, 'spectral' | 'edits'>) => void;
  undo: () => void;
  redo: () => void;
  canUndo: boolean;
  canRedo: boolean;
}

export function useDraftState(startKind: DatasetKind, startDraft: DatasetDraft): DraftState {
  const [start] = useState({ kind: startKind, draft: startDraft });
  const { value, edit, fill, undo, redo, canUndo, canRedo } = useHistory(start, isSame);
  const { kind, draft } = value ?? start;
  const change = (next: (draft: DatasetDraft) => DatasetDraft) =>
    edit(({ kind, draft }) => ({ kind, draft: next(draft) }));
  return {
    kind,
    draft,
    setKind: (next) => next !== kind && edit(() => ({ kind: next, draft: newDraft(next) })),
    addItem: (key) => change((now) => withItem(now, key, EMPTY_ITEM)),
    editItem: (key, edit) => change((now) => withItemEdited(now, key, edit)),
    removeItem: (key) => change((now) => withoutDatasetItem(now, key)),
    setSpectral: (changed) =>
      change((now) => ({ ...now, spectral: { ...now.spectral, ...changed } })),
    setEdits: (changed) => change((now) => ({ ...now, edits: { ...now.edits, ...changed } })),
    setFootprint: (footprint) => change((now) => ({ ...now, footprint })),
    keepOver: (said) => fill(({ kind, draft }) => ({ kind, draft: { ...draft, ...said } })),
    undo,
    redo,
    canUndo,
    canRedo,
  };
}
