// The places of the frame of the Studio that the screen shown fills, from
// wherever it is in the page: in its bar the name of what it shows and
// its actions, under the bar the lines on it, and in the bar of the foot
// what is selected on a map and what is under the pointer. The frame has a
// Place of each; what is put InSlot is drawn there, and stays part of the
// screen that puts it (its contexts, its events).
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useId,
  useMemo,
  useState,
  type ReactNode,
} from 'react';
import { createPortal } from 'react-dom';

type SlotName = 'name' | 'actions' | 'notices' | 'selection' | 'readout';
type Elements = Partial<Record<SlotName, HTMLElement | null>>;

// The maps on the page, the one last under the pointer first, each with
// whether it has a selection
type Maps = { id: string; selected: boolean }[];

interface Slots {
  elements: Elements;
  set: (name: SlotName, element: HTMLElement | null) => void;
  maps: Maps;
  setMaps: (change: (maps: Maps) => Maps) => void;
}

const Context = createContext<Slots | null>(null);

function useSlots() {
  const slots = useContext(Context);
  if (slots === null) throw new Error('a slot of the frame is used out of a SlotsProvider');
  return slots;
}

export function SlotsProvider({ children }: { children: ReactNode }) {
  const [elements, setElements] = useState<Elements>({});
  const [maps, setMaps] = useState<Maps>([]);
  const value = useMemo(
    () => ({
      elements,
      set: (name: SlotName, element: HTMLElement | null) =>
        setElements((was) => (was[name] === element ? was : { ...was, [name]: element })),
      maps,
      setMaps,
    }),
    [elements, maps],
  );
  return <Context.Provider value={value}>{children}</Context.Provider>;
}

export function Slot({ name, className }: { name: SlotName; className?: string }) {
  const { set } = useSlots();
  // The same each time, so that it is told of its element once
  const [tell] = useState(() => (element: HTMLElement | null) => set(name, element));
  return <div ref={tell} className={className} />;
}

export function InSlot({ name, children }: { name: SlotName; children: ReactNode }) {
  const element = useSlots().elements[name];
  return element ? createPortal(children, element) : null;
}

// Whether the selection of a map is the one that the bar of the foot shows,
// of the maps on the page that have one (e.g. the views of a galaxy): that
// of the map last under the pointer; and what a map calls as it is
export function useSelectionSlot(selected: boolean): [boolean, () => void] {
  const id = useId();
  const { maps, setMaps } = useSlots();
  useEffect(() => {
    setMaps((was) => [...was, { id, selected: false }]);
    return () => setMaps((was) => was.filter((map) => map.id !== id));
  }, [id, setMaps]);
  useEffect(
    () => setMaps((was) => was.map((map) => (map.id === id ? { id, selected } : map))),
    [id, selected, setMaps],
  );
  const toFront = useCallback(
    () =>
      setMaps((was) =>
        was[0]?.id === id
          ? was
          : [...was.filter((map) => map.id === id), ...was.filter((map) => map.id !== id)],
      ),
    [id, setMaps],
  );
  return [maps.find((map) => map.selected)?.id === id, toFront];
}
