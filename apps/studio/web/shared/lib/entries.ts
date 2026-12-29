// The entries of the browser's history that are of the page, each with a
// number, as its state: so the page knows how far another is from the one
// shown, and whether there is one before and after it. The tab keeps the
// last number, so that this outlives a reload.
import { createStore, useStore } from './store';

const LAST = 'gbkfit-studio:last-entry';

// The numbers of the entry shown and of the last one
const entries = createStore({ at: 0, last: 0 });

const numberNow = () => (window.history.state as { entry?: number } | null)?.entry;

function makeLast(at: number): void {
  sessionStorage.setItem(LAST, String(at));
  entries.set({ at, last: at });
}

// As the page starts: at an entry it had before it was loaded again, or at
// one of its own
export function startEntries(): void {
  const at = numberNow();
  if (at !== undefined) {
    entries.set({ at, last: Math.max(at, Number(sessionStorage.getItem(LAST))) });
    return;
  }
  window.history.replaceState({ entry: 0 }, '');
  makeLast(0);
}

// Go to an address: at an entry after the one shown, or at that one
export function pushEntry(address: string): void {
  const at = entries.get().at + 1;
  window.history.pushState({ entry: at }, '', address);
  makeLast(at);
}
export function replaceEntry(address: string): void {
  window.history.replaceState(window.history.state, '', address);
}

// As the browser went to another entry: how many after the one shown before
// it is (negative: before it). That of an address typed has no number yet
export function arrivedAt(): number {
  const { at, last } = entries.get();
  const next = numberNow();
  if (next !== undefined) {
    entries.set({ at: next, last });
    return next - at;
  }
  window.history.replaceState({ entry: at + 1 }, '');
  makeLast(at + 1);
  return 1;
}

export function useEntries(): { hasBefore: boolean; hasAfter: boolean } {
  const { at, last } = useStore(entries);
  return { hasBefore: at > 0, hasAfter: at < last };
}
