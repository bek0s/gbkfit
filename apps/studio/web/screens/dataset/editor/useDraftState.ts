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

// A draft of a kind as the user edits it, with its history. Each edit is one of the draft as it
// is by then: a file that was being copied comes into what was edited since.
export interface DraftState {
  kind: DatasetKind;
  draft: DatasetDraft;
  // Another kind: a new draft of it
  setKind: (kind: DatasetKind) => void;
  addItem: (key: string) => void;
  editItem: (key: string, edit: (item: DatasetItem) => DatasetItem) => void;
  removeItem: (key: string) => void;
  setSpectral: (changed: Partial<Spectral>) => void;
  setEdits: (changed: Partial<PrepEdits>) => void;
  setFootprint: (footprint: FileArray | undefined) => void;
  // What was said of the files before, of the new ones too (see useKeptOver): no step of the
  // history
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
