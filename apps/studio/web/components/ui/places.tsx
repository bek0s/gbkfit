// The places of the frame of the Studio that the screen shown fills, from
// wherever it is in the page: in its bar the name of what it shows and
// its actions, under the bar the lines on it, and in the bar of the foot
// what is under the pointer. The frame has a Place of each; what is put
// InPlace is drawn there, and stays part of the screen that puts it (its
// contexts, its events).
import { createContext, useContext, useMemo, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';

type PlaceName = 'name' | 'actions' | 'notices' | 'readout';
type Elements = Partial<Record<PlaceName, HTMLElement | null>>;

const Context = createContext<{ elements: Elements; set: (name: PlaceName, element: HTMLElement | null) => void } | null>(null);

function usePlaces() {
  const places = useContext(Context);
  if (places === null) throw new Error('a place of the frame is used out of a PlacesProvider');
  return places;
}

export function PlacesProvider({ children }: { children: ReactNode }) {
  const [elements, setElements] = useState<Elements>({});
  const value = useMemo(() => ({ elements, set: (name: PlaceName, element: HTMLElement | null) => setElements((was) => (was[name] === element ? was : { ...was, [name]: element })) }), [elements]);
  return <Context.Provider value={value}>{children}</Context.Provider>;
}

export function Place({ name, className }: { name: PlaceName; className?: string }) {
  const { set } = usePlaces();
  // (the same each time, so that it is told of its element once)
  const [tell] = useState(() => (element: HTMLElement | null) => set(name, element));
  return <div ref={tell} className={className} />;
}

export function InPlace({ name, children }: { name: PlaceName; children: ReactNode }) {
  const element = usePlaces().elements[name];
  return element ? createPortal(children, element) : null;
}
