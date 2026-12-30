// The slots of the frame of the Studio, which the shown screen fills from anywhere on the page. The
// bar at the top has slots for the name of the shown piece and for the actions. Under the bar is a
// slot for messages. The bar at the bottom has slots for the selection on a map and for the values
// under the pointer. The frame renders each slot once. What a screen puts into a slot is drawn
// there, but it still belongs to the screen, with its contexts and events.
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

// The maps on the page and whether each has a selection. The map that was last under the pointer
// comes first.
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
  // The function stays the same between renders, so that React calls it only once for the element
  const [tell] = useState(() => (element: HTMLElement | null) => set(name, element));
  return <div ref={tell} className={className} />;
}

export function InSlot({ name, children }: { name: SlotName; children: ReactNode }) {
  const element = useSlots().elements[name];
  return element ? createPortal(children, element) : null;
}

// Several maps on a page can have a selection, e.g. the views of a galaxy, but the bar at the
// bottom shows only one. This says whether it is the selection of this map, and gives the function
// that a map calls when the pointer is over it. The map that was last under the pointer is shown.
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
