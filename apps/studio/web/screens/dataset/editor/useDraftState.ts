import { useState } from 'react';
import { newDraft, withItem, withoutItem, type Draft } from '@/entities/dataset/draft';
import type { FileArray, Item } from '@/entities/dataset/item';
import type { Kind } from '@/entities/dataset/kinds';
import type { Edits } from '@/entities/dataset/prepEdits';
import type { Spectral } from '@/entities/dataset/spectralAxis';
import { useHistory } from '@/features/drafts/useHistory';
import { isSame } from '@/shared/lib/same';

// A draft of a kind as the user edits it, with its history
export interface DraftState {
  kind: Kind;
  draft: Draft;
  // Another kind: a new draft of it
  setKind: (kind: Kind) => void;
  setItem: (key: string, item: Item) => void;
  removeItem: (key: string) => void;
  setSpectral: (spectral: Spectral) => void;
  setEdits: (edits: Edits) => void;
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
    setItem: (key, item) => change((now) => withItem(now, key, item)),
    removeItem: (key) => change((now) => withoutItem(now, key)),
    setSpectral: (spectral) => change((now) => ({ ...now, spectral })),
    setEdits: (edits) => change((now) => ({ ...now, edits })),
    setFootprint: (footprint) => change((now) => ({ ...now, footprint })),
    keepOver: (said) => fill(({ kind, draft }) => ({ kind, draft: { ...draft, ...said } })),
    undo,
    redo,
    canUndo,
    canRedo,
  };
}
