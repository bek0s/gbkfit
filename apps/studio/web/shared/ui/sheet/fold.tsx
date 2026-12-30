// Folds are parts of the page that can hide their content, e.g. a section of a sheet. A fold gives
// its content a way to open the fold. Folds can be inside each other, so a field that a problem
// leads to can open all the folds around it. The content of a closed fold stays on the page and is
// only hidden, so that its problems are still known.
import { createContext, useContext, useMemo, type ReactNode } from 'react';

export interface Fold {
  // The id of the fold's element on the page
  id: string;
  open: () => void;
  // The fold around this one; null if there is none
  outer: Fold | null;
}

const Context = createContext<Fold | null>(null);

// Tells the content of a fold about the fold. `open` must stay the same function between renders,
// e.g. by useCallback.
export function FoldScope({
  id,
  open,
  children,
}: {
  id: string;
  open: () => void;
  children: ReactNode;
}) {
  const outer = useContext(Context);
  const fold = useMemo(() => ({ id, open, outer }), [id, open, outer]);
  return <Context.Provider value={fold}>{children}</Context.Provider>;
}

// The innermost fold around the calling component; null if there is none
export function useFold(): Fold | null {
  return useContext(Context);
}

// Open a fold and all the folds around it
export function openFolds(fold: Fold | null): void {
  for (let at = fold; at !== null; at = at.outer) at.open();
}

// Whether a fold is the fold with an id, or lies inside it
export function isWithin(fold: Fold | null, id: string): boolean {
  for (let at = fold; at !== null; at = at.outer) if (at.id === id) return true;
  return false;
}
