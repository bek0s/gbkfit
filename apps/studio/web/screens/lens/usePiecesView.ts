import { useState } from 'react';
import { useOpenParts } from '@/features/parts/useOpenParts';

const without = (names: ReadonlySet<string>, name: string) =>
  new Set([...names].filter((each) => each !== name));

export type PiecesView = ReturnType<typeof usePiecesView>;

// The state of the pieces of a lens on the screen, by the names of the pieces: which pieces are
// unfolded in the sheet, which are hidden in the picture, and which piece is selected. The picture
// has handles for the selected piece. The state is kept when pieces are added, removed or renamed,
// and after an undo. The hidden and the selected pieces are forgotten when the user leaves the
// screen.
export function usePiecesView(lens: string, names: string[]) {
  const open = useOpenParts('lens', lens, names[0]);
  const [hidden, setHidden] = useState<ReadonlySet<string>>(new Set());
  const [selected, setSelected] = useState<string | null>(null);
  const isAlone = (name: string) =>
    names.length > 1 &&
    !hidden.has(name) &&
    names.every((each) => each === name || hidden.has(each));
  // Selects a piece and unfolds it, e.g. after it was added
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
    // Selects a piece and unfolds it. If the piece is selected already, this is undone.
    select: (name: string) => {
      if (name !== selected) return show(name);
      setSelected(null);
      if (open.isOpen(name)) open.toggle(name);
    },
    selectNone: () => setSelected(null),
    hide: (name: string) =>
      setHidden((now) => (now.has(name) ? without(now, name) : new Set([...now, name]))),
    // Hides all other pieces, or shows all pieces if the others are hidden already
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
