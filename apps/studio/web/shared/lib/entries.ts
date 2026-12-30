// The entries of the browser's history that belong to the page. The state of each entry is its
// number, so the page knows how far one entry is from another, and whether there are entries before
// and after the shown one. The tab stores the number of the last entry, so that the number is still
// known after a reload.
import { createStore, useStore } from './store';

const LAST = 'gbkfit-studio:last-entry';

// The number of the shown entry, and the number of the last entry
const entries = createStore({ at: 0, last: 0 });

const numberNow = () => (window.history.state as { entry?: number } | null)?.entry;

function makeLast(at: number): void {
  sessionStorage.setItem(LAST, String(at));
  entries.set({ at, last: at });
}

// Called once as the page starts. After a reload the shown entry already has a number. Otherwise
// the shown entry becomes number 0.
export function startEntries(): void {
  const at = numberNow();
  if (at !== undefined) {
    entries.set({ at, last: Math.max(at, Number(sessionStorage.getItem(LAST))) });
    return;
  }
  window.history.replaceState({ entry: 0 }, '');
  makeLast(0);
}

// Show an address as a new entry after the shown entry
export function pushEntry(address: string): void {
  const at = entries.get().at + 1;
  window.history.pushState({ entry: at }, '', address);
  makeLast(at);
}
// Change the address of the shown entry
export function replaceEntry(address: string): void {
  window.history.replaceState(window.history.state, '', address);
}

// Called when the browser has moved to another entry. Returns how many entries it moved forward;
// the number is negative if it moved back. An address that the user typed gives an entry without a
// number, which is then numbered as the next one.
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
