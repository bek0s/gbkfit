// Tools that a view puts in the head of its pane, e.g. those for the selection on its map. Dockview
// renders the head and the content of a pane separately. So the head provides an empty element, and
// the content fills it through a portal (see shared/ui/slots).
import { createContext, useContext, useMemo, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';

type Elements = Record<string, HTMLElement | null>;

const Places = createContext<{
  elements: Elements;
  set: (pane: string, element: HTMLElement | null) => void;
}>({ elements: {}, set: () => {} });
const Pane = createContext('');

// Holds the elements of all the panes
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

// The empty element in the head of a pane
export function PaneToolsPlace({ pane }: { pane: string }) {
  const { set } = useContext(Places);
  // React calls a ref again whenever the function is a new one, so the function is made once
  const [tell] = useState(() => (element: HTMLElement | null) => set(pane, element));
  return <span ref={tell} />;
}

// Tells the content of a pane the id of the pane
export function PaneScope({ pane, children }: { pane: string; children: ReactNode }) {
  return <Pane.Provider value={pane}>{children}</Pane.Provider>;
}

// Renders its children in the head of the pane
export function PaneTools({ children }: { children: ReactNode }) {
  const element = useContext(Places).elements[useContext(Pane)];
  return element ? createPortal(children, element) : null;
}
