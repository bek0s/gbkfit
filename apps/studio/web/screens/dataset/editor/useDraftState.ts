import { useState } from 'react';
import {
  newDraft,
  withItem,
  withItemEdited,
  withoutItem,
  type Draft,
} from '@/entities/dataset/draft';
import { EMPTY_ITEM, type FileArray, type Item } from '@/entities/dataset/item';
import type { Kind } from '@/entities/dataset/kinds';
import type { Edits } from '@/entities/dataset/prepEdits';
import type { Spectral } from '@/entities/dataset/spectralAxis';
import { useHistory } from '@/features/drafts/useHistory';
import { isSame } from '@/shared/lib/same';

// A draft of a kind as the user edits it, with its history. Each edit is one of the draft as it
// is by then: a file that was being copied comes into what was edited since.
export interface DraftState {
  kind: Kind;
  draft: Draft;
  // Another kind: a new draft of it
  setKind: (kind: Kind) => void;
  addItem: (key: string) => void;
  editItem: (key: string, edit: (item: Item) => Item) => void;
  removeItem: (key: string) => void;
  setSpectral: (changed: Partial<Spectral>) => void;
  setEdits: (changed: Partial<Edits>) => void;
  setFootprint: (footprint: FileArray | undefined) => void;
  // What was said of the files before, of the new ones too (see useKeptOver): no step of the
  // history
  keepOver: (said: Pick<Draft, 'spectral' | 'edits'>) => void;
  undo: () => void;
  redo: () => void;
  canUndo: boolean;
  canRedo: boolean;
}

export function useDraftState(startKind: Kind, startDraft: Draft): DraftState {
  const [start] = useState({ kind: startKind, draft: startDraft });
  const { value, edit, fill, undo, redo, canUndo, canRedo } = useHistory(start, isSame);
  const { kind, draft } = value ?? start;
  const change = (next: (draft: Draft) => Draft) =>
    edit(({ kind, draft }) => ({ kind, draft: next(draft) }));
  return {
    kind,
    draft,
    setKind: (next) => next !== kind && edit(() => ({ kind: next, draft: newDraft(next) })),
    addItem: (key) => change((now) => withItem(now, key, EMPTY_ITEM)),
    editItem: (key, edit) => change((now) => withItemEdited(now, key, edit)),
    removeItem: (key) => change((now) => withoutItem(now, key)),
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
