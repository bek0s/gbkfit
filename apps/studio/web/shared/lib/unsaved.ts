// What the user would lose by leaving the screen: edits that are not saved, and typed numbers that
// a field has refused (see ui/field/refused). Code that leaves the screen asks the user first (see
// location/pageLocation). The browser asks too when the page is closed or loaded again.
import { useEffect, type RefObject } from 'react';
import { createStore } from './store';

export interface Refused {
  kind: 'refused';
  // The name of the field, and why the field refused the number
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

// Add a loss. The returned function removes it again.
export function addLoss(loss: Loss): () => void {
  change([...losses.get(), loss]);
  return () => change(losses.get().filter((other) => other !== loss));
}

// Whether leaving the screen would lose anything. With `takesEdits` the edits move along with the
// user, so only refused numbers count.
export const wouldLose = (takesEdits = false): boolean =>
  losses.get().some(({ kind }) => kind === 'refused' || !takesEdits);

// Called when the user decides to leave the screen all the same
export const forgetLosses = (): void => change([]);

export function useUnsaved(isUnsaved: boolean) {
  useEffect(() => (isUnsaved ? addLoss({ kind: 'edits' }) : undefined), [isUnsaved]);
}
