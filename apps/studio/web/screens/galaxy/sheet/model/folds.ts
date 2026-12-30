// What of the model of a galaxy is unfolded: its pieces, and the items of each.
import { createContext, useContext, useState } from 'react';
import type { OpenParts } from '@/features/parts/useOpenParts';
import { ofWorkspace } from '@/shared/api/workspace';
import { useRemembered } from '@/shared/lib/remember';

export interface Folds extends Omit<OpenParts, 'toggle'> {
  // Folds or unfolds a piece by its line, which stays where it is
  toggle: (part: string, line: HTMLElement) => void;
  // The items of a piece, by their keys, e.g. 'vptraits'
  isItemOpen: (part: string, item: string) => boolean;
  setItems: (part: string, items: string[], isOpen: boolean) => void;
  // Keeps a line where it is as what is around it folds or unfolds
  keep: (line: HTMLElement) => void;
  // The parameter whose values are open, by its name: one at a time
  values: string | null;
  toggleValues: (param: string) => void;
}

export const FoldsContext = createContext<Folds | null>(null);

export function useFolds(): Folds {
  const folds = useContext(FoldsContext);
  if (folds === null) throw new Error('a part of the model of a galaxy is used out of it');
  return folds;
}

// The key of a part of the mass, apart from that of a component of the same name,
// which is its name
export const massKey = (name: string) => `mass:${name}`;

// The folds of the model of a galaxy. The items are all folded at first, and are kept as
// their pieces fold and unfold, and in this browser, for the galaxy.
export function useModelFolds({
  project,
  name,
  open,
  keep,
}: {
  project: string;
  name: string;
  open: OpenParts;
  keep: (line: HTMLElement) => void;
}): Folds {
  const [items, setItems] = useRemembered<Record<string, string[]>>(
    ofWorkspace(`galaxy-folds:${project}/${name}`),
    {},
  );
  const [values, setValues] = useState<string | null>(null);
  return {
    ...open,
    toggle: (part, line) => {
      keep(line);
      open.toggle(part);
    },
    rename: (from, to) => {
      setItems(({ [from]: moved, ...rest }) => (moved ? { ...rest, [to]: moved } : rest));
      open.rename(from, to);
    },
    isItemOpen: (part, item) => items[part]?.includes(item) ?? false,
    setItems: (part, changed, isOpen) =>
      setItems((all) => {
        const others = (all[part] ?? []).filter((item) => !changed.includes(item));
        return { ...all, [part]: isOpen ? [...others, ...changed] : others };
      }),
    keep,
    values,
    toggleValues: (param) => setValues((was) => (was === param ? null : param)),
  };
}
