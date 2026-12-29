// What of the model of a galaxy is unfolded: its pieces, and the items of each.
import { createContext, useContext, useState } from 'react';
import { ofWorkspace } from '@/shared/api/workspace';
import { useRemembered } from '@/shared/lib/remember';

export interface Folds {
  isOpen: (piece: string) => boolean;
  // Folds or unfolds a piece by its line, which stays where it is
  toggle: (piece: string, line: HTMLElement) => void;
  setAll: (pieces: string[], isOpen: boolean) => void;
  show: (piece: string) => void;
  // Of a piece that has another key, or is gone
  rename: (from: string, to: string) => void;
  forget: (piece: string) => void;
  // The items of a piece, by their keys, e.g. 'vptraits'
  isItemOpen: (piece: string, item: string) => boolean;
  setItems: (piece: string, items: string[], isOpen: boolean) => void;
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

// The folds of the model of a galaxy. The pieces unfolded are the screen's, in the
// order they were; the items are all folded at first, and are kept as their pieces
// fold and unfold, and in this browser, for the galaxy.
export function useModelFolds({
  project,
  name,
  open,
  onOpen,
  keep,
}: {
  project: string;
  name: string;
  open: string[];
  onOpen: (change: (open: string[]) => string[]) => void;
  keep: (line: HTMLElement) => void;
}): Folds {
  const [items, setItems] = useRemembered<Record<string, string[]>>(
    ofWorkspace(`galaxy-folds:${project}/${name}`),
    {},
  );
  const [values, setValues] = useState<string | null>(null);
  return {
    isOpen: (piece) => open.includes(piece),
    toggle: (piece, line) => {
      keep(line);
      onOpen((all) =>
        all.includes(piece) ? all.filter((other) => other !== piece) : [...all, piece],
      );
    },
    setAll: (pieces, isOpen) =>
      onOpen((all) => [
        ...all.filter((piece) => !pieces.includes(piece)),
        ...(isOpen ? pieces : []),
      ]),
    show: (piece) => onOpen((all) => [...all.filter((other) => other !== piece), piece]),
    rename: (from, to) => {
      setItems(({ [from]: moved, ...rest }) => (moved ? { ...rest, [to]: moved } : rest));
      onOpen((all) => all.map((piece) => (piece === from ? to : piece)));
    },
    forget: (piece) => onOpen((all) => all.filter((other) => other !== piece)),
    isItemOpen: (piece, item) => items[piece]?.includes(item) ?? false,
    setItems: (piece, changed, isOpen) =>
      setItems((all) => {
        const others = (all[piece] ?? []).filter((item) => !changed.includes(item));
        return { ...all, [piece]: isOpen ? [...others, ...changed] : others };
      }),
    keep,
    values,
    toggleValues: (param) => setValues((was) => (was === param ? null : param)),
  };
}
