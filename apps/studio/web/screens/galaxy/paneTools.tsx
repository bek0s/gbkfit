// The tools of what a pane of the views of a galaxy shows (e.g. those that
// select on its map), in the head of the pane: the head keeps a place for
// them, and what the pane shows, drawn apart from its head, fills it (as
// the screens fill the places of the frame: see ui/places).
import { createContext, useContext, useMemo, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';

type Elements = Record<string, HTMLElement | null>;

const Places = createContext<{
  elements: Elements;
  set: (pane: string, element: HTMLElement | null) => void;
}>({ elements: {}, set: () => {} });
const Pane = createContext('');

// (of all the panes)
export function PaneToolsProvider({ children }: { children: ReactNode }) {
  const [elements, setElements] = useState<Elements>({});
  const value = useMemo(
    () => ({
      elements,
      set: (pane: string, element: HTMLElement | null) =>
        setElements((was) => ({ ...was, [pane]: element })),
    }),
    [elements],
  );
  return <Places.Provider value={value}>{children}</Places.Provider>;
}

// The place of the tools in the head of a pane, by its id
export function PaneToolsPlace({ pane }: { pane: string }) {
  const { set } = useContext(Places);
  // (the same each time, so that it is told of its element once)
  const [tell] = useState(() => (element: HTMLElement | null) => set(pane, element));
  return <span ref={tell} />;
}

// What a pane shows, by the id of the pane
export function PaneScope({ pane, children }: { pane: string; children: ReactNode }) {
  return <Pane.Provider value={pane}>{children}</Pane.Provider>;
}

// The tools, in the head of the pane they are of
export function PaneTools({ children }: { children: ReactNode }) {
  const element = useContext(Places).elements[useContext(Pane)];
  return element ? createPortal(children, element) : null;
}
