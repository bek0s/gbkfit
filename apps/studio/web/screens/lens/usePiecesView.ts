import { useState } from 'react';

interface State {
  // Those unfolded; null: the first, as the screen opens
  open: Set<string> | null;
  hidden: Set<string>;
  selected: string | null;
}

const added = (names: Set<string>, name: string) => new Set([...names, name]);
const without = (names: Set<string>, name: string) =>
  new Set([...names].filter((each) => each !== name));
const toggled = (names: Set<string>, name: string) =>
  names.has(name) ? without(names, name) : added(names, name);

export type PiecesView = ReturnType<typeof usePiecesView>;

// What the screen shows of the pieces of a lens, by their names: those unfolded, those
// hidden in the picture, and the one selected, whose handles are in the picture. It is not
// saved; it is kept as pieces are added, removed or renamed, and through an undo.
export function usePiecesView(names: string[]) {
  const [{ open, hidden, selected }, setState] = useState<State>({
    open: null,
    hidden: new Set(),
    selected: null,
  });
  const change = (to: (state: State & { open: Set<string> }) => Partial<State>) =>
    setState((state) => {
      const known = { ...state, open: state.open ?? new Set(names.slice(0, 1)) };
      return { ...known, ...to(known) };
    });
  const isAlone = (name: string) =>
    names.length > 1 &&
    !hidden.has(name) &&
    names.every((each) => each === name || hidden.has(each));
  return {
    open: open ?? new Set(names.slice(0, 1)),
    hidden,
    selected,
    isAlone,
    fold: (name: string) => change((now) => ({ open: toggled(now.open, name) })),
    foldAll: (isOpen: boolean) => change(() => ({ open: new Set(isOpen ? names : []) })),
    // Selects a piece and unfolds it, e.g. as it is added
    show: (name: string) => change((now) => ({ selected: name, open: added(now.open, name) })),
    // The same, or, if it was selected, folds it and selects it no longer
    select: (name: string) =>
      change((now) =>
        now.selected === name
          ? { selected: null, open: without(now.open, name) }
          : { selected: name, open: added(now.open, name) },
      ),
    selectNone: () => change(() => ({ selected: null })),
    hide: (name: string) => change((now) => ({ hidden: toggled(now.hidden, name) })),
    // Hides every other piece, or none if they are
    showAlone: (name: string) =>
      change(() => ({
        hidden: new Set(isAlone(name) ? [] : names.filter((each) => each !== name)),
      })),
    // Follows a piece renamed, or removed (null)
    rename: (from: string, to: string | null) =>
      change((now) => {
        const swap = (set: Set<string>) =>
          new Set([...set].flatMap((name) => (name === from ? (to ?? []) : name)));
        return {
          open: swap(now.open),
          hidden: swap(now.hidden),
          selected: now.selected === from ? to : now.selected,
        };
      }),
  };
}
