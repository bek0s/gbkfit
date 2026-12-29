import { useState } from 'react';
import { useOpenParts } from '@/features/parts/useOpenParts';

const without = (names: ReadonlySet<string>, name: string) =>
  new Set([...names].filter((each) => each !== name));

export type PiecesView = ReturnType<typeof usePiecesView>;

// What the screen shows of the pieces of a lens, by their names: those unfolded in its
// sheet, those hidden in the picture, and the one selected, whose handles are in the
// picture. It is kept as pieces are added, removed or renamed, and through an undo; what
// is hidden and selected, until the screen is left.
export function usePiecesView(lens: string, names: string[]) {
  const open = useOpenParts('lens', lens, names[0]);
  const [hidden, setHidden] = useState<ReadonlySet<string>>(new Set());
  const [selected, setSelected] = useState<string | null>(null);
  const isAlone = (name: string) =>
    names.length > 1 &&
    !hidden.has(name) &&
    names.every((each) => each === name || hidden.has(each));
  // Selects a piece and unfolds it, e.g. as it is added
  const show = (name: string) => {
    setSelected(name);
    open.show(name);
  };
  return {
    open,
    hidden,
    selected,
    isAlone,
    show,
    // The same, or, if it was selected, folds it and selects it no longer
    select: (name: string) => {
      if (name !== selected) return show(name);
      setSelected(null);
      if (open.isOpen(name)) open.toggle(name);
    },
    selectNone: () => setSelected(null),
    hide: (name: string) =>
      setHidden((now) => (now.has(name) ? without(now, name) : new Set([...now, name]))),
    // Hides every other piece, or none if they are
    showAlone: (name: string) =>
      setHidden(new Set(isAlone(name) ? [] : names.filter((each) => each !== name))),
    rename: (from: string, to: string) => {
      open.rename(from, to);
      setHidden((now) => new Set([...now].map((name) => (name === from ? to : name))));
      if (selected === from) setSelected(to);
    },
    forget: (name: string) => {
      open.forget(name);
      setHidden((now) => without(now, name));
      if (selected === name) setSelected(null);
    },
  };
}
