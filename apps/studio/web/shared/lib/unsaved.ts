// What leaving the screen would lose: the edits of its parts that are not
// saved, and the numbers typed that no field can take (see
// ui/field/refused). What leaves it asks first (see location/place), and so
// does the browser, as the page is closed or loaded again.
import { useEffect, type RefObject } from 'react';
import { createStore } from './store';

export interface Refused {
  kind: 'refused';
  // What the number is of, and why it is none of its own
  label: string;
  message: string;
  element: RefObject<HTMLElement | null>;
}

type Loss = { kind: 'edits' } | Refused;

export const losses = createStore<readonly Loss[]>([]);

const warn = (event: BeforeUnloadEvent) => event.preventDefault();

function change(next: readonly Loss[]): void {
  losses.set(next);
  if (next.length > 0) window.addEventListener('beforeunload', warn);
  else window.removeEventListener('beforeunload', warn);
}

// One more, until what this returns is called
export function addLoss(loss: Loss): () => void {
  change([...losses.get(), loss]);
  return () => change(losses.get().filter((other) => other !== loss));
}

// Whether leaving would lose anything (takesEdits: what leaves takes the
// edits with it)
export const wouldLose = (takesEdits = false): boolean =>
  losses.get().some(({ kind }) => kind === 'refused' || !takesEdits);

// As the user leaves the screen all the same
export const forgetLosses = (): void => change([]);

export function useUnsaved(isUnsaved: boolean) {
  useEffect(() => (isUnsaved ? addLoss({ kind: 'edits' }) : undefined), [isUnsaved]);
}
