// The numbers typed in the boxes of the page that are none their fields
// can take (see NumberInput): each stays as typed, marked, while its value
// is still the one before it. They are counted with the errors of the
// screen (see ProblemCounter), and leaving it asks first (see
// project/place), as what is typed goes with the page.
import { useLayoutEffect, useSyncExternalStore, type RefObject } from 'react';

interface Refused {
  // What the number is of, and why it is none of its own
  label: string;
  message: string;
  element: RefObject<HTMLElement | null>;
}

let refused: readonly Refused[] = [];
const listeners = new Set<() => void>();

// As the page is closed or loaded again, the browser asks
const warn = (event: BeforeUnloadEvent) => event.preventDefault();

function change(next: readonly Refused[]) {
  refused = next;
  if (next.length > 0) window.addEventListener('beforeunload', warn);
  else window.removeEventListener('beforeunload', warn);
  for (const listener of listeners) listener();
}

const subscribe = (listener: () => void) => {
  listeners.add(listener);
  return () => void listeners.delete(listener);
};

export const refusedNow = () => refused;

// As the user leaves the screen all the same
export const forgetRefused = () => change([]);

export function useRefused(): readonly Refused[] {
  return useSyncExternalStore(subscribe, refusedNow);
}

// Counts the number typed in a box while it is refused (message: why;
// null: it is not)
export function useRefusal(
  label: string,
  message: string | null,
  element: RefObject<HTMLElement | null>,
) {
  useLayoutEffect(() => {
    if (message === null) return;
    const own: Refused = { label, message, element };
    change([...refused, own]);
    return () => change(refused.filter((other) => other !== own));
  }, [label, message, element]);
}
